"""Generarea rezumatelor cu LLM-ul si criticii anti-halucinatii.

Rezumatul de capitol trece prin doua etape: generare, apoi verificare cu un
model dedicat (CRITICISM_MODEL, de obicei mai mic decat LLM_MODEL). Etapa de
verificare este optionala si poate rula intr-un proces separat, pentru a nu
blooca firul principal pe o masina cu memorie limitata.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

from langchain_ollama import OllamaLLM

from pdfqa import state
from pdfqa.config.models import (
    CRITICISM_MAX_SECONDS,
    CRITICISM_MODEL,
    CRITICISM_TIMEOUT_MULTIPLIER,
    CRITICISM_USE_PROCESS,
    LLM_MODEL,
    USE_OLLAMA_GPU,
)
from pdfqa.core.language import _force_language
from pdfqa.core.logging_utils import live_log, logger
from pdfqa.core.text_utils import clean_summary, termeni_nejustificati
from pdfqa.prompts.templates import (
    DEFAULT_PROMPTS,
    _ensure_format_instruction,
    _ensure_language_instruction,
    _format_author_style_hint,
    _format_language_instruction,
    _safe_format,
    get_prompt_template,
)
from pdfqa.state import EMBEDDINGS_DEVICE

# ----------------------------------------------------------------------
# _book_summary_snippet
# ----------------------------------------------------------------------

def _book_summary_snippet(text, max_chars):
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    head_len = max(0, int(max_chars * 0.65))
    tail_len = max_chars - head_len
    head = text[:head_len].rstrip()
    tail = text[-tail_len:].lstrip() if tail_len > 0 else ""
    return f"{head}\n...\n{tail}" if tail else head


# ----------------------------------------------------------------------
# _build_book_summaries_text
# ----------------------------------------------------------------------

def _build_book_summaries_text(chapters_with_summaries, max_total_chars=24000, min_per_chapter=120, max_per_chapter=600):
    chapters_with_summaries = chapters_with_summaries or []
    n = len(chapters_with_summaries)
    if n == 0:
        return ""
    per_budget = max(min_per_chapter, min(max_per_chapter, int(max_total_chars / max(1, n))))
    def _build(per):
        parts = []
        for i, ch in enumerate(chapters_with_summaries):
            title = ch.get('title', '')
            summary = (ch.get('summary') or '').strip()
            if (not summary) or summary.startswith("⏭️") or summary.startswith("⚠️"):
                summary = (ch.get('content') or '').strip()
            snippet = _book_summary_snippet(summary, per)
            parts.append(f"CAPITOL {i+1} ({title}): {snippet}")
        return "\n\n".join(parts)
    text = _build(per_budget)
    if len(text) > max_total_chars and per_budget > min_per_chapter:
        shrink = max(min_per_chapter, int(per_budget * (max_total_chars / max(1, len(text))) * 0.95))
        if shrink < per_budget:
            text = _build(shrink)
    return text


# ----------------------------------------------------------------------
# _book_summary_level_config
# ----------------------------------------------------------------------

def _book_summary_level_config(level):
    try:
        level = int(level)
    except Exception:
        level = 3
    configs = {
        1: {"max_total_chars": 12000, "min_per_chapter": 80, "max_per_chapter": 350, "word_limit": "250-400", "style_hint": "foarte concis, doar ideile principale"},
        2: {"max_total_chars": 18000, "min_per_chapter": 100, "max_per_chapter": 500, "word_limit": "450-700", "style_hint": "succint dar complet"},
        3: {"max_total_chars": 24000, "min_per_chapter": 120, "max_per_chapter": 600, "word_limit": "700-1100", "style_hint": "standard, bine structurat"},
        4: {"max_total_chars": 36000, "min_per_chapter": 160, "max_per_chapter": 900, "word_limit": "1100-1800", "style_hint": "detaliat, cu conexiuni între capitole"},
        5: {"max_total_chars": 48000, "min_per_chapter": 200, "max_per_chapter": 1200, "word_limit": "1800-2600", "style_hint": "foarte detaliat, cu accent pe final și concluzii"},
    }
    return configs.get(level, configs[3])


# ----------------------------------------------------------------------
# multiprocess_criticize_task
# ----------------------------------------------------------------------

def multiprocess_criticize_task(critic_data):
    """Task executat în proces separat pentru criticism AI - CU STIL NARATIV"""
    try:
        import logging
        import os
        import random

        from langchain_ollama import OllamaLLM
        
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        random.seed(os.getpid())
        
        # Extrage datele corect
        original_text = critic_data.get('original_text', '')
        summary = critic_data.get('summary', '')
        chapter_title = critic_data.get('chapter_title', 'Capitol Necunoscut')
        llm_model_name = critic_data.get('llm_model', 'mistral')
        
        logging.info(f"📊 START MULTIPROCESS: Criticism pentru '{chapter_title}'")
        
        # Reinstantiere LLM
        state.llm = OllamaLLM(model=llm_model_name, temperature=0)
        
        prompt_template = critic_data.get("criticism_prompt") or DEFAULT_PROMPTS["criticism_prompt"]
        prompt_critic = _safe_format(
            prompt_template,
            chapter_title=chapter_title,
            original_text=original_text[:4000],
            summary=summary,
            language_instruction=("Respond in English." if critic_data.get("language") == "en" else "Răspunde în limba română.")
        )
        lang_inst = "Respond only in English. DO NOT USE other languages." if critic_data.get("language") == "en" else "Răspunde doar în limba română. NU folosi cuvinte din alte limbi."
        prompt_critic = _ensure_language_instruction(prompt_critic, lang_inst)
        prompt_critic = _ensure_format_instruction(prompt_critic)

        # Invocăm LLM-ul
        corrected = state.llm.invoke(prompt_critic)
        corrected = corrected.strip()
        
        logging.info(f"✅ FINAL MULTIPROCESS: Criticism pentru '{chapter_title}'")
        return corrected
        
    except Exception as e:
        import logging
        import traceback
        logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
        logging.error(f"⚠️ Eroare la criticism în multiprocess pentru '{critic_data.get('chapter_title', 'Unknown')}': {e}")
        logging.error(traceback.format_exc())
        return critic_data.get('summary', 'Rezumat indisponibil')


# ----------------------------------------------------------------------
# validate_critic_data
# ----------------------------------------------------------------------

def validate_critic_data(critic_data):
    """Validează dacă datele pentru criticism sunt complete"""
    required_fields = ['original_text', 'summary', 'chapter_title', 'llm_model']
    missing_fields = [field for field in required_fields if field not in critic_data or not critic_data[field]]
    
    if missing_fields:
        return False, f"Lipsesc câmpurile: {missing_fields}"
    return True, "OK"


# ----------------------------------------------------------------------
# criticize_summary
# ----------------------------------------------------------------------

def criticize_summary(original_text, summary, chapter_title="", llm_instance=None, criticism_model_name=None):
    """Verifică acuratețea rezumatului și îl transformă în stil narativ."""
    if llm_instance is None:
        llm_instance = state.llm
    
    try:
        # Daca avem model dedicat pentru criticism, folosim unul separat.
        # criticism_model_name vine din UI (dropdown); CRITICISM_MODEL e implicitul.
        _critic_model = (criticism_model_name or CRITICISM_MODEL).strip() or CRITICISM_MODEL
        if _critic_model and _critic_model != LLM_MODEL:
            try:
                llm_instance = OllamaLLM(model=_critic_model, temperature=0)
            except Exception:
                pass
        # Promptul vine din presetul ales de utilizator (vezi set_runtime_prompts).
        # _safe_format lasa intacte placeholder-urile neintroduse, deci un preset
        # personalizat fara {original_text} nu arunca KeyError.
        prompt_critic = _safe_format(
            get_prompt_template("criticism_prompt"),
            chapter_title=chapter_title,
            original_text=original_text[:4000],
            summary=summary,
            language_instruction=_format_language_instruction()
        )
        prompt_critic = _ensure_language_instruction(prompt_critic, _format_language_instruction())
        prompt_critic = _ensure_format_instruction(prompt_critic)

        if llm_instance is None:
            return summary
        corrected = llm_instance.invoke(prompt_critic)
        return corrected.strip()
    except Exception as e:
        logger.warning(f"⚠️ Eroare la criticare: {e}")
        return summary


# ----------------------------------------------------------------------
# summarize_chapter_adaptive
# ----------------------------------------------------------------------

def _atentioneaza_termeni_inventati(rezumat, sursa):
    """Logheaza termenii din rezumat care nu apar in textul capitolului.

    Nu corectam nimic - un cuvant strain poate fi sinonim legitim, dar
    merita un ochi uman. In Liber arbitru, modelul a inventat "stat de
    histerie post-partulara" si "o accidentare", cuvinte care nu apar in
    carte. Fara acest semnal, utilizatorul le descopera abia dupa ce a
    citit rezumatul si s-a straduit sa deduca intentia modelului.
    """
    gasiti = termeni_nejustificati(rezumat, sursa)
    if gasiti:
        cuvinte = ", ".join(c for _, c in gasiti)
        logger.warning(
            "🔍 %d termeni in rezumat care nu apar in textul sursa "
            "(posibile inventii, verifica): %s",
            len(gasiti),
            cuvinte,
        )
    return gasiti


def summarize_chapter_adaptive(content, chapter_title="", level=3, enable_criticism=True, llm_instance=None, criticism_model_name=None):
    """
    Generează rezumat adaptiv în funcție de nivelul ales - CU VALIDARE DATE
    """
    
    if llm_instance is None:
        llm_instance = state.llm
    
    try:
        # Configurație nivele (ca înainte)
        level_configs = {
            1: {"max_chars": 1500, "words": "100-150", "style": "concis"},
            2: {"max_chars": 2500, "words": "200-300", "style": "succint"},
            3: {"max_chars": 4000, "words": "400-600", "style": "standard"},
            4: {"max_chars": 6000, "words": "800-1200", "style": "detaliat"},
            5: {"max_chars": 8000, "words": "1600-2400", "style": "comprehensiv"}
        }
        
        if level not in level_configs:
            level = 3
            
        config = level_configs[level]
        
        # Procesăm întregul capitol (fără limitare)
        
        # Prompt adaptiv (configurabil)
        style_instructions = {
            1: "Foarte concis, doar esențialul",
            2: "Succint dar complet",
            3: "Bine structurat și clar",
            4: "Detaliat cu exemple",
            5: "Foarte detaliat cu toate aspectele"
        }
        style_hint = style_instructions[level]
        prompt_template = get_prompt_template("chapter_prompt")
        prompt = _safe_format(
            prompt_template,
            style_hint=style_hint,
            style_hint_upper=style_hint.upper(),
            word_limit=config["words"],
            content=content,
            chapter_title=chapter_title,
            author_style_hint=_format_author_style_hint(),
            language_instruction=_format_language_instruction()
        )
        prompt = _ensure_language_instruction(prompt, _format_language_instruction())
        prompt = _ensure_format_instruction(prompt)
        t_summary = time.time()
        summary = llm_instance.invoke(prompt)
        summary = summary.strip()
        # Enforce language if needed
        summary = _force_language(summary, state.runtime_language, llm_instance=llm_instance)
        summary_seconds = int(time.time() - t_summary)
        # live_log(f"   [TIMING] {chapter_title}: rezumat={summary_seconds}s")
        
        # === CRITICARE CU VALIDARE DATE ===
        if enable_criticism:
            live_log(f"   [INFO] Criticism pentru: {chapter_title}...")
            
            try:
                # Pregătește datele pentru multiprocessing criticism CU VALIDARE
                critic_data = {
                    'original_text': content,
                    'summary': summary,
                    'chapter_title': chapter_title,
                    'llm_model': (criticism_model_name or CRITICISM_MODEL),
                    'criticism_prompt': get_prompt_template("criticism_prompt"),
                    'language': state.runtime_language
                }
                
                # Validează datele înainte de a le trimite
                is_valid, validation_msg = validate_critic_data(critic_data)
                if not is_valid:
                    raise ValueError(f"Date invalide pentru criticism: {validation_msg}")
                
                # Timeout dinamic pentru criticism: max(fix, 5x rezumat)
                crit_timeout = int(max(CRITICISM_MAX_SECONDS, summary_seconds * CRITICISM_TIMEOUT_MULTIPLIER))
                live_log(f"   [INFO] Criticism timeout: {crit_timeout}s (rezumat={summary_seconds}s, x{CRITICISM_TIMEOUT_MULTIPLIER:.1f})")
                # if crit_timeout > CRITICISM_TIMEOUT_CAP:
                    # crit_timeout = CRITICISM_TIMEOUT_CAP
                # live_log(
                    # f"   [INFO] Criticism timeout: {crit_timeout}s "
                    # f"(rezumat={summary_seconds}s, x{CRITICISM_TIMEOUT_MULTIPLIER:.1f}, cap={CRITICISM_TIMEOUT_CAP}s)"
                # )
                
                t_crit = time.time()
                if CRITICISM_USE_PROCESS:
                    # Execută criticism cu limitare resurse (proces separat)
                    with ProcessPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(multiprocess_criticize_task, critic_data)
                        try:
                            corrected_summary = future.result(timeout=crit_timeout)
                            summary = corrected_summary
                            crit_seconds = int(time.time() - t_crit)
                            live_log(f"   [TIMING] {chapter_title}: criticism(proc)={crit_seconds}s")
                        except Exception:
                            live_log(f"   [WARN] Criticism timeout ({crit_timeout}s). Folosesc rezumatul necritic.")
                else:
                    # Criticism în procesul curent (mai stabil pe Windows)
                    try:
                        from concurrent.futures import ThreadPoolExecutor as _CritPool
                        with _CritPool(max_workers=1) as executor:
                            fut = executor.submit(criticize_summary, content, summary, chapter_title, llm_instance, criticism_model_name=criticism_model_name)
                            summary = fut.result(timeout=crit_timeout)
                        crit_seconds = int(time.time() - t_crit)
                        live_log(f"   [TIMING] {chapter_title}: criticism(local)={crit_seconds}s")
                    except Exception:
                        live_log(f"   [WARN] Criticism timeout ({crit_timeout}s). Folosesc rezumatul necritic.")
                
            except Exception as e:
                # Fallback la criticism în procesul principal
                live_log(f"   [WARN] Criticism multiproc esuat: {str(e)[:80]}...")
                live_log("   [INFO] Fallback criticism local...")
                try:
                    t_crit = time.time()
                    from concurrent.futures import ThreadPoolExecutor as _CritPool
                    with _CritPool(max_workers=1) as executor:
                        fut = executor.submit(criticize_summary, content, summary, chapter_title, llm_instance, criticism_model_name=criticism_model_name)
                        summary = fut.result(timeout=crit_timeout)
                    crit_seconds = int(time.time() - t_crit)
                    live_log(f"   [TIMING] {chapter_title}: criticism(fallback)={crit_seconds}s")
                except Exception:
                    live_log(f"   [WARN] Criticism timeout ({crit_timeout}s). Folosesc rezumatul necritic.")

        # Stochează timpii în chapter pentru sumar final
        try:
            state.timing_summary_stats["summary"].append(summary_seconds)
            if enable_criticism:
                state.timing_summary_stats["criticism"].append(crit_seconds)
        except Exception:
            pass
        # Curățare deterministă: același model scrie altfel la capitolul 2 și
        # la capitolul 5 (preambul, bold, liste cu bullet). Nu e vina modelului
        # - promptul nu impune formatul, deci el improvizează. Curățarea aici
        # face ca toate capitolele să arate la fel, indiferent de model.
        curatat = clean_summary(summary)
        _atentioneaza_termeni_inventati(curatat or summary, content)
        return curatat or summary
        
    except Exception as e:
        return f"⚠️ Eroare la nivel {level}: {str(e)}"


# ----------------------------------------------------------------------
# generate_book_summary
# ----------------------------------------------------------------------

def generate_book_summary(chapters_with_summaries, selected_level=3, enable_criticism=True, llm_model_name=None, criticism_model_name=None):
    """Generează rezumat general detaliat - CU CRITICISM OPTIMIZAT"""
    # Modelele efective: din UI sau implicitele (acelasi pattern ca in chapters.py)
    from pdfqa.config.models import CRITICISM_MODEL as _CRITICISM_IMPLICIT
    from pdfqa.config.models import LLM_MODEL as _LLM_IMPLICIT
    llm_model_name = (llm_model_name or _LLM_IMPLICIT).strip() or _LLM_IMPLICIT
    criticism_model_name = (criticism_model_name or _CRITICISM_IMPLICIT).strip() or _CRITICISM_IMPLICIT
    try:
        # Concatenăm rezumatele capitolelor (limităm lungimea pentru eficiență)
        book_level_cfg = _book_summary_level_config(selected_level)
        max_total_chars = int(os.getenv('BOOK_SUMMARY_INPUT_CHARS', str(book_level_cfg.get('max_total_chars', 24000))))
        min_per_chapter = int(os.getenv('BOOK_SUMMARY_MIN_PER_CHAPTER_CHARS', str(book_level_cfg.get('min_per_chapter', 120))))
        max_per_chapter = int(os.getenv('BOOK_SUMMARY_MAX_PER_CHAPTER_CHARS', str(book_level_cfg.get('max_per_chapter', 600))))
        summaries_text = _build_book_summaries_text(
            chapters_with_summaries,
            max_total_chars=max_total_chars,
            min_per_chapter=min_per_chapter,
            max_per_chapter=max_per_chapter,
        )
        prompt_template = get_prompt_template("general_prompt")
        prompt = _safe_format(
            prompt_template,
            summaries_text=summaries_text,
            author_style_hint=_format_author_style_hint(),
            language_instruction=_format_language_instruction()
        )
        prompt = _ensure_language_instruction(prompt, _format_language_instruction())
        prompt = _ensure_format_instruction(prompt)
        try:
            style_hint = (book_level_cfg or {}).get('style_hint', '')
            word_limit = (book_level_cfg or {}).get('word_limit', '')
            if state.runtime_language == 'en':
                if style_hint or word_limit:
                    prompt = f"GENERAL SUMMARY INSTRUCTIONS (linked to speed):\n- Style: {style_hint}\n- Target: {word_limit} words\n\n{prompt}"
            else:
                if style_hint or word_limit:
                    prompt = f"INSTRUCȚIUNI REZUMAT GENERAL (legate de viteză):\n- Stil: {style_hint}\n- Țintă: {word_limit} cuvinte\n\n{prompt}"
        except Exception:
            pass
        book_summary = state.llm.invoke(prompt)
        book_summary = book_summary.strip()
        
        # === CRITICARE PENTRU REZUMAT GENERAL CU LIMITARE RESURSE ===
        if enable_criticism:
            live_log("   🔍 Criticăm rezumatul general...")
            
            try:
                # Simplificăm conținutul pentru criticism (doar esențialul)
                simplified_context = "\n".join([ch['content'][:500] for ch in chapters_with_summaries[:3]])
                
                # Date pentru multiprocessing criticism
                critic_data = {
                    'original_text': simplified_context,
                    'summary': book_summary,
                    'chapter_title': "Rezumat General",
                    'llm_model': criticism_model_name
                }
                
                # Execută în proces separat CU LIMITĂRI SEVERE
                with ProcessPoolExecutor(max_workers=1) as executor:  # Doar 1 worker!
                    future = executor.submit(multiprocess_criticize_task, critic_data)
                    corrected_summary = future.result(timeout=240)  # 4 minute timeout
                    
                book_summary = corrected_summary
                live_log("   ✅ Rezumat general criticat și corectat")
                
            except Exception as e:
                # Fallback la criticism în procesul principal
                live_log(f"   ⚠️ Multiprocessing criticism general eșuat: {str(e)[:100]}...")
                live_log("   🔁 Fallback la criticism în procesul principal...")
                # Simplificăm conținutul pentru criticare
                simplified_context = "\n".join([ch['content'][:500] for ch in chapters_with_summaries[:3]])
                book_summary = criticize_summary(simplified_context, book_summary, "Rezumat General", criticism_model_name=criticism_model_name)
                live_log("   ✅ Rezumat general criticat în fallback")

        return clean_summary(book_summary) or book_summary
    except Exception as e:
        return f"⚠️ Eroare la rezumat general: {str(e)}"


# ----------------------------------------------------------------------
# multiprocess_book_summary_task
# ----------------------------------------------------------------------

def multiprocess_book_summary_task(summary_data):
    """Task executat în proces separat pentru generarea rezumatului general"""
    try:
        import os
        import random

        from langchain_ollama import OllamaLLM
        
        # Setează un seed diferit pentru fiecare proces
        random.seed(os.getpid())
        
        # Extrage datele
        chapters_with_summaries = summary_data['chapters']
        llm_model_name = summary_data['llm_model']
        
        selected_level = summary_data.get('selected_level', 3)
        # Reinstantiere LLM pentru procesul curent
        state.llm = OllamaLLM(model=llm_model_name, temperature=0)
        
        # === LOG START ===
        import logging
        logging.info("📊 START MULTIPROCESS: Rezumat general")
        
        # Generare rezumat general manual (fără dependențe externe)
        try:
            # Concatenăm rezumatele capitolelor (limităm lungimea pentru eficiență)
            book_level_cfg = _book_summary_level_config(selected_level)
            max_total_chars = int(os.getenv('BOOK_SUMMARY_INPUT_CHARS', str(book_level_cfg.get('max_total_chars', 24000))))
            min_per_chapter = int(os.getenv('BOOK_SUMMARY_MIN_PER_CHAPTER_CHARS', str(book_level_cfg.get('min_per_chapter', 120))))
            max_per_chapter = int(os.getenv('BOOK_SUMMARY_MAX_PER_CHAPTER_CHARS', str(book_level_cfg.get('max_per_chapter', 600))))
            summaries_text = _build_book_summaries_text(
                chapters_with_summaries,
                max_total_chars=max_total_chars,
                min_per_chapter=min_per_chapter,
                max_per_chapter=max_per_chapter,
            )
            prompt_template = summary_data.get("general_prompt") or DEFAULT_PROMPTS["general_prompt"]
            author_style_hint = ""
            if summary_data.get("author_style_enabled"):
                style_text = summary_data.get("author_style_prompt") or DEFAULT_PROMPTS.get("author_style_prompt", "")
                style_text = style_text.strip()
                if style_text:
                    author_style_hint = f"STIL AUTOR (opțional): {style_text}"
            prompt = _safe_format(
                prompt_template,
                summaries_text=summaries_text,
                author_style_hint=author_style_hint,
                language_instruction=("Respond in English." if summary_data.get("language") == "en" else "Răspunde în limba română.")
            )
            lang_inst = "Respond only in English. DO NOT USE other languages." if summary_data.get("language") == "en" else "Răspunde doar în limba română. NU folosi cuvinte din alte limbi."
            prompt = _ensure_language_instruction(prompt, lang_inst)
            prompt = _ensure_format_instruction(prompt)
            # Invocăm direct LLM-ul
            try:
                style_hint = (book_level_cfg or {}).get('style_hint', '')
                word_limit = (book_level_cfg or {}).get('word_limit', '')
                if summary_data.get('language') == 'en':
                    if style_hint or word_limit:
                        prompt = f"GENERAL SUMMARY INSTRUCTIONS (linked to speed):\n- Style: {style_hint}\n- Target: {word_limit} words\n\n{prompt}"
                else:
                    if style_hint or word_limit:
                        prompt = f"INSTRUCȚIUNI REZUMAT GENERAL (legate de viteză):\n- Stil: {style_hint}\n- Țintă: {word_limit} cuvinte\n\n{prompt}"
            except Exception:
                pass
            book_summary = state.llm.invoke(prompt)
            book_summary = book_summary.strip()
            # Enforce language if needed
            target_lang = "en" if summary_data.get("language") == "en" else "ro"
            book_summary = _force_language(book_summary, target_lang, llm_instance=state.llm)
            
            logging.info("✅ FINAL MULTIPROCESS: Rezumat general generat cu succes")
            return clean_summary(book_summary) or book_summary
            
        except Exception as invoke_error:
            logging.error(f"⚠️ Eroare la invocare LLM în multiprocess: {invoke_error}")
            # Fallback la mesaj de eroare
            return f"⚠️ Eroare la generare rezumat general: {str(invoke_error)}"
        
    except Exception as e:
        import logging
        logging.error(f"⚠️ Eroare la generare rezumat general în multiprocess: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return f"⚠️ Eroare multiprocessing rezumat general: {str(e)}"


# ----------------------------------------------------------------------
# process_single_chapter_fallback
# ----------------------------------------------------------------------

def process_single_chapter_fallback(args):
    """Fallback pentru procesare capitol individual - versiune simplificată"""
    chapter, selected_level, enable_criticism, llm_model_name, criticism_model_name, bookmark_pages, processed_pages = args
    try:
        # Logare clară GPU/CPU (în thread principal)
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            device_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
            logger.info(f"GPU/CPU diag (thread): cuda_available={cuda_available}, device={device_name}, EMBEDDINGS_DEVICE={EMBEDDINGS_DEVICE}, USE_OLLAMA_GPU={USE_OLLAMA_GPU}")
        except Exception as _e:
            logger.info(f"GPU/CPU diag (thread) eșuat: {_e}")

        # Reinstantiere LLM
        from langchain_ollama import OllamaLLM
        state.llm = OllamaLLM(model=llm_model_name, temperature=0)
        
        
        # Procesare
        logger.info(f"🔹 START capitol (thread): {chapter['title']} (len={len(chapter.get('content',''))})")
        summary = summarize_chapter_adaptive(
            content=chapter['content'],
            chapter_title=chapter['title'],
            level=selected_level,
            enable_criticism=enable_criticism,
            llm_instance=state.llm,
            criticism_model_name=criticism_model_name
        )
        logger.info(f"✅ FINAL capitol (thread): {chapter['title']} (summary_len={len(summary) if isinstance(summary, str) else 'n/a'})")
        
        chapter['summary'] = summary
        return chapter
        
    except Exception as e:
        logger.error(f"❌ EROARE capitol (thread): {chapter['title']} - {e}")
        chapter['summary'] = f"⚠️ Eroare fallback: {str(e)}"
        return chapter
