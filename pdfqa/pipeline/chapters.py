"""Faza 1 a procesarii: rezumatele pe capitole, in paralel.

Capitolele sunt prelucrate cu un pool de max. 4 thread-uri (in acelasi
proces, ca sa ramana GPU-ul disponibil). Fiecare capitol are un timeout
adaptiv, calculat din viteza observata pana acum; capitolele care expira
sunt reluate o singura data, pe text trunchiat si fara criticism.

Functia intoarce None daca utilizatorul a oprit procesarea, caz in care
orchestratorul trebuie sa se opreasca imediat.
"""
import copy
import json
import time
from collections import deque
from concurrent.futures import wait
from pathlib import Path

from langchain_ollama import OllamaLLM

from pdfqa.chapters.ordering import get_bookmark_order, order_chapters_by_bookmarks
from pdfqa.chapters.tree import _get_tree_info_for_filename, build_hierarchy_summaries
from pdfqa.config.paths import UPLOAD_FOLDER
from pdfqa.core.logging_utils import live_log, logger
from pdfqa.core.text_utils import format_time
from pdfqa.llm.summarize import (
    process_single_chapter_fallback,
    summarize_chapter_adaptive,
)


def summarize_chapters_parallel(state, chapters, original_filename, selected_level,
                                   enable_criticism, gen_chapter_summaries_checkbox,
                                   max_timeout_minutes_val, min_timeout_minutes_val, log_phase,
                                   llm_model_name=None, criticism_model_name=None):
    # Modelele efective: din UI sau implicitele. Le rezolvam aici pentru ca
    # pipeline-ul primeste apeluri si din teste sau din alte puncte.
    from pdfqa.config.models import CRITICISM_MODEL as _CRITICISM_IMPLICIT
    from pdfqa.config.models import LLM_MODEL as _LLM_IMPLICIT
    llm_model_name = (llm_model_name or _LLM_IMPLICIT).strip() or _LLM_IMPLICIT
    criticism_model_name = (criticism_model_name or _CRITICISM_IMPLICIT).strip() or _CRITICISM_IMPLICIT
    # === OPTIMIZARE 1: MULTIPROCESSING PENTRU REZUMATE PE CAPITOLE ===
    chapters_with_summaries = []
    if gen_chapter_summaries_checkbox and chapters:
        live_log("🚀 Încep procesare paralelă a capitolelor cu multiprocessing optimizat...")
        if state.stop_processing_flag:
            live_log("🛑 Procesare oprită imediat (hard stop).")
            return None
    
        # OPTIMIZARE: DETERMINĂ NUMĂRUL OPTIM DE PROCESOARE
        import multiprocessing as mp
    
        # Pregătește datele pentru multiprocessing
        chapter_tasks = [(
            chapter, 
            selected_level, 
            enable_criticism, 
            llm_model_name,
            criticism_model_name,
            chapter.get('bookmark_pages', 0),
            chapter.get('processed_pages', 0)
        ) for chapter in chapters]
    
        # Map pentru a ține evidența capitolelor
        chapter_map = {i: chapter for i, chapter in enumerate(chapters)}
    
        # Execută în paralel cu ThreadPool (păstrează GPU în același proces)
        processed_chapters = []
        completed_count = 0
        total_chapters = len(chapters)

        max_workers = min(4, mp.cpu_count())
        live_log(f"🔧 Multiprocessing activ cu {max_workers} workeri (din {mp.cpu_count()} total)")
    
        # Timeout adaptiv per capitol (în funcție de dimensiune + criticism)
        def get_chapter_timeout_seconds(chapter):
            # Formula mai relaxată + timeout minim mai mare
            base = len(chapter.get('content', '')) / 120 + 120  # mai permisiv
            # Criticism-ul dublează de obicei timpul
            if enable_criticism:
                base *= 2
            # Limite rezonabile
            max_seconds = max_timeout_minutes_val * 60
            min_seconds = min_timeout_minutes_val * 60
            return int(max(min_seconds, min(max_seconds, base)))

        # Estimare adaptivă bazată pe capitolele deja procesate
        def effective_len_for_level(text_len):
            return text_len

        total_effective_chars = 0
        total_seconds = 0.0

        def estimate_timeout_for_chapter(ch):
            # Dinamic: folosim istoricul de viteza daca exista, altfel un baseline fara cap de 60s
            effective_len = effective_len_for_level(len(ch.get('content', '')))
            if total_effective_chars > 0 and total_seconds > 0:
                avg_speed = total_effective_chars / total_seconds  # caractere/sec
            else:
                avg_speed = 200  # baseline (caractere/sec)
            est = effective_len / max(avg_speed, 1) + 10  # estimare de baza
            if enable_criticism:
                est *= 2
            max_seconds = max_timeout_minutes_val * 60
            min_seconds = min_timeout_minutes_val * 60
            # Timeout real = 5x estimare (cu limite min/max)
            est_clamped = max(min_seconds, min(max_seconds, est * 5))
            return int(est_clamped)

        from concurrent.futures import ThreadPoolExecutor
        # Fallback doar după timeout: truncare + procesare secvențială (fără criticism)
        TIMEOUT_FALLBACK_TRUNCATE_FRAC = 0.50   # initial 0.4 - adica 40% din text
        TIMEOUT_FALLBACK_MIN_CHARS = 6000
        TIMEOUT_FALLBACK_MAX_CHARS = 30000
        in_flight = {}  # future -> index
        start_times = {}
        time_limits = {}
        pending = deque(range(len(chapters)))
        timed_out = set()
        timed_out_any = False
        timed_out_chapters = []

        def submit_next(executor):
            if not pending:
                return
            idx = pending.popleft()
            ch = chapter_map[idx]
            timeout_s = estimate_timeout_for_chapter(ch)
            # Folosim o copie ca thread-ul sa nu modifice capitolul original
            task = list(chapter_tasks[idx])
            task[0] = copy.deepcopy(ch)
            fut = executor.submit(process_single_chapter_fallback, tuple(task))
            in_flight[fut] = idx
            start_times[idx] = time.time()
            time_limits[idx] = timeout_s

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            for _ in range(min(max_workers, len(chapters))):
                submit_next(executor)

            while in_flight:
                if state.stop_processing_flag:
                    live_log("🛑 Procesare oprită imediat (hard stop).")
                    return None
                done, _ = wait(in_flight, timeout=0.5)
                for future in done:
                    index = in_flight.pop(future)
                    chapter = chapter_map[index]
                    elapsed = time.time() - start_times[index]
                    timeout_s = time_limits[index]
                    try:
                        result = future.result()
                        if index in timed_out:
                            # Daca l-am marcat deja ca timeout, ignoram rezultatul.
                            continue
                        summary_text = (result.get('summary', '') if isinstance(result, dict) else '')
                        if isinstance(summary_text, str) and (summary_text.strip() == "" or summary_text.strip().startswith("⚠️")):
                            live_log(f"   ⚠️ Rezumat posibil eșuat pentru {chapter['title']} (durată {int(elapsed)}s)")
                        processed_chapters.append(result)
                        state.current_progress_chapters.append(result)
                        completed_count += 1
                        bookmark_pages = chapter.get('bookmark_pages', 0)
                        processed_pages = chapter.get('processed_pages', 0)
                        if bookmark_pages == processed_pages:
                            pages_text = f"{bookmark_pages} pagini"
                        else:
                            pages_text = f"pagini -> bookmarks: {bookmark_pages}, procesate: {processed_pages}"
                        full_len = len(chapter.get('content', ''))
                        live_log(f"   📊 Progres: {completed_count}/{total_chapters} - {chapter['title']} [{pages_text} / {full_len} caractere] ✅ Finalizat")

                        # Actualizează istoricul după capitol finalizat
                        effective_len = effective_len_for_level(len(chapter.get('content', '')))
                        total_effective_chars += effective_len
                        total_seconds += max(elapsed, 0.001)
                    except Exception as e:
                        live_log(f"   ❌ Eroare thread pentru {chapter['title']}: {e}")
                        chapter['summary'] = f"⚠️ Eroare thread: {str(e)}"
                        processed_chapters.append(chapter)
                        state.current_progress_chapters.append(chapter)
                        completed_count += 1
                    submit_next(executor)

                # Timeout real: daca un capitol nu se finalizeaza la timp, il marcam ca sarit
                now = time.time()
                for fut, idx in list(in_flight.items()):
                    elapsed = now - start_times[idx]
                    timeout_s = time_limits[idx]
                    if elapsed > timeout_s and idx not in timed_out:
                        timed_out.add(idx)
                        timed_out_any = True
                        ch = chapter_map[idx]
                        ch['timeout_exceeded'] = True
                        ch['summary'] = "Capitol sarit (timeout) - adaugat fara criticism"
                        full_len = len(ch.get('content', ''))
                        bookmark_pages = ch.get('bookmark_pages', 0)
                        processed_pages = ch.get('processed_pages', 0)
                        if bookmark_pages == processed_pages:
                            pages_text = f"{bookmark_pages} pagini"
                        else:
                            pages_text = f"pagini -> bookmarks: {bookmark_pages}, procesate: {processed_pages}"
                        # live_log(f"   ⏰ Capitol sarit (timeout): {ch['title']} ({int(elapsed)}s > {timeout_s}s)")
                        processed_chapters.append(ch)
                        state.current_progress_chapters.append(ch)
                        completed_count += 1
                        timed_out_chapters.append(ch)
                        live_log(f"   📊 Progres: {completed_count}/{total_chapters} - {ch['title']} [{pages_text} / {full_len} caractere] ⏭️ Sarit (timeout) fara criticism")
                        try:
                            fut.cancel()
                        except Exception:
                            pass
                        in_flight.pop(fut, None)
                        submit_next(executor)
        finally:
            # Daca exista timeout-uri, nu asteptam thread-urile blocate
            executor.shutdown(wait=not timed_out_any, cancel_futures=True)

        # Fallback: retry cu truncare doar pentru capitolele expirate (paralel limitat)
        if timed_out_chapters:
            # === Setare fallback (doar aici) ===
            FALLBACK_WORKERS = 4  # ajustează ușor la 3 dacă vrei test
            fb_workers = max(1, FALLBACK_WORKERS)
            live_log(f"🛠️ Retry fallback pentru {len(timed_out_chapters)} capitole (truncare {TIMEOUT_FALLBACK_TRUNCATE_FRAC * 100}%, {fb_workers} workeri)")
            fallback_start = time.time()
        
            # LLM dedicat pentru fallback, cu num_thread limitat (nu afectează procesarea normală)
            llm_fallback = None
            try:
                llm_fallback = OllamaLLM(model=llm_model_name, temperature=0, num_thread=2)
                live_log(f"🔧 LLM fallback: num_thread=2, model={llm_model_name}")
            except Exception as e:
                live_log(f"⚠️ LLM fallback (num_thread) eșuat: {e}")

            def _fallback_task(ch):
                try:
                    original_len = len(ch.get('content', ''))
                    target_len = int(original_len * TIMEOUT_FALLBACK_TRUNCATE_FRAC)
                    target_len = max(TIMEOUT_FALLBACK_MIN_CHARS, min(TIMEOUT_FALLBACK_MAX_CHARS, target_len))
                    if original_len > target_len:
                        fallback_content = ch['content'][:target_len]
                    else:
                        fallback_content = ch['content']
                    summary = summarize_chapter_adaptive(
                        content=fallback_content,
                        chapter_title=ch['title'],
                        level=selected_level,
                        enable_criticism=False,
                        llm_instance=llm_fallback or state.llm
                    )
                    ch['summary'] = summary
                    ch['timeout_exceeded'] = False
                    return ch, None, target_len, original_len
                except Exception as e:
                    return ch, e, 0, len(ch.get('content', ''))

            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=fb_workers) as fb_exec:
                futures = [fb_exec.submit(_fallback_task, ch) for ch in timed_out_chapters]
                for fut in as_completed(futures):
                    if state.stop_processing_flag:
                        live_log("🛑 Procesare oprită imediat (hard stop).")
                        return None
                    ch, err, target_len, original_len = fut.result()
                    if err is None:
                        if original_len > target_len:
                            pct = (target_len / max(original_len, 1)) * 100.0
                            live_log(f"   ✂️ Trunchiez '{ch['title']}' la {target_len} caractere (din {original_len}) ~{pct:.1f}%")
                        live_log(f"   ✅ Fallback OK: {ch['title']}")
                    else:
                        live_log(f"   ❌ Fallback eșuat: {ch['title']} - {err}")
            fallback_duration = time.time() - fallback_start
            live_log(f"🏁 Fallback complet: {len(timed_out_chapters)} capitole în {format_time(fallback_duration)} (workeri={fb_workers})")
    
        # Sortăm capitolele după ordinea originală
        chapter_order_map = {chapter['title']: i for i, chapter in enumerate(chapters)}
        def get_original_order(chapter):
            return chapter_order_map.get(chapter['title'], 999)
        processed_chapters.sort(key=get_original_order)

        if timed_out_any:
            live_log("⚠️ Unele capitole au intrat in timeout; continui fara a astepta thread-urile blocate.")
    
        chapters_with_summaries = processed_chapters
        live_log(f"✅ Am procesat {len(chapters_with_summaries)} capitole cu multiprocessing")
        log_phase("Generare capitole")
    
        # Ordonează capitolele după bookmarks (dacă există)
        try:
            bookmark_order = get_bookmark_order(original_filename)
            if bookmark_order:
                chapters_with_summaries = order_chapters_by_bookmarks(chapters_with_summaries, bookmark_order)
                logger.info("Capitole ordonate după bookmarks (post-procesare, cu duplicate)")
        except Exception as e:
            logger.warning(f"Nu am putut ordona capitolele după bookmarks: {e}")
    
        # Rezumate ierarhice pe baza bookmarks (dacă există)
        hierarchy_summaries = []
        try:
            tree_info = _get_tree_info_for_filename(original_filename)
            if tree_info:
                # Încarcă capitolele existente din rulările anterioare pentru rezumat
                # cumulativ al Părinților (Scenariul: adăugare progresivă de copii)
                _previous_chapters_for_hierarchy = []
                _prev_file = Path(UPLOAD_FOLDER) / f"{original_filename}_summary.json"
                if _prev_file.exists():
                    try:
                        with open(_prev_file, 'r', encoding='utf-8') as _f:
                            _prev_data = json.load(_f)
                        _previous_chapters_for_hierarchy = _prev_data.get('chapters', [])
                        if _previous_chapters_for_hierarchy:
                            live_log(f"📚 Ierarhie cumulativă: {len(_previous_chapters_for_hierarchy)} capitole existente + {len(chapters_with_summaries)} noi")
                    except Exception as _e:
                        logger.warning(f"Nu am putut citi capitolele anterioare pentru ierarhie: {_e}")

                hierarchy_summaries = build_hierarchy_summaries(
                    tree_info,
                    chapters_with_summaries,
                    selected_level,
                    state.llm,
                    all_existing_chapters=_previous_chapters_for_hierarchy,
                    llm_model_name=llm_model_name,
                    criticism_model_name=criticism_model_name
                )
                if hierarchy_summaries:
                    live_log(f"✅ Rezumate ierarhice generate: {len(hierarchy_summaries)} noduri")
                    logger.info(f"Rezumate ierarhice generate: {len(hierarchy_summaries)} noduri")
        except Exception as e:
            logger.warning(f"Nu am putut genera rezumate ierarhice: {e}")
    
    else:
        # Fără rezumate pe capitole, dar păstrăm conținutul pentru rezumatul general
        live_log("⏭️ Sar peste rezumate pe capitole (dezactivat)")
        hierarchy_summaries = []  # Nu generăm ierarhie fără rezumate de capitole
        for chapter in chapters:
            if 'summary' not in chapter:
                chapter['summary'] = "⏭️ Rezumat dezactivat"
            chapters_with_summaries.append(chapter)
            state.current_progress_chapters.append(chapter)


    return chapters_with_summaries, hierarchy_summaries
