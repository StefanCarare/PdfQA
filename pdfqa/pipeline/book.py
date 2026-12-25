"""Faza 2 a procesarii: rezumatul general al cartii.

Ruleaza intr-un proces separat (ProcessPoolExecutor) ca memoria GPU sa fie
eliberata. Daca procesul separat esueaza, se repeta in procesul principal.
"""
import time
from concurrent.futures import ProcessPoolExecutor

from pdfqa.core.logging_utils import live_log
from pdfqa.core.text_utils import (
    estimate_book_summary_time_learn,
    format_time,
    record_actual_time,
)
from pdfqa.llm.summarize import generate_book_summary, multiprocess_book_summary_task
from pdfqa.prompts.templates import DEFAULT_PROMPTS, get_prompt_template


def generate_book_summary_parallel(state, chapters, chapters_with_summaries, selected_level,
                                   enable_criticism, gen_book_summary_checkbox,
                                   log_phase, llm_model_name=None, criticism_model_name=None):
    """Genereaza rezumatul general. Intoarce textul rezumatului."""
    # Modelele efective: din UI sau implicitele (acelasi pattern ca in chapters.py)
    from pdfqa.config.models import CRITICISM_MODEL as _CRITICISM_IMPLICIT
    from pdfqa.config.models import LLM_MODEL as _LLM_IMPLICIT
    llm_model_name = (llm_model_name or _LLM_IMPLICIT).strip() or _LLM_IMPLICIT
    criticism_model_name = (criticism_model_name or _CRITICISM_IMPLICIT).strip() or _CRITICISM_IMPLICIT
    if state.stop_processing_flag:
        live_log("⏭️ Sar peste rezumat general (procesare oprită)")
        book_summary = "⏭️ Rezumat general anulat - procesare oprită de utilizator"
    else:        
        if gen_book_summary_checkbox and chapters_with_summaries:
            # Obține estimarea pentru înregistrare:
            avg_chapter_len = sum(len(ch.get('content', '')) for ch in chapters) / max(len(chapters), 1)
            estimated_book_duration = estimate_book_summary_time_learn(len(chapters), avg_chapter_len)
        
            live_log(f"Generez rezumat general... [estimare: {format_time(estimated_book_duration)}, model={llm_model_name}]")
        
            # OPTIMIZARE: Folosim multiprocessing pentru rezumatul general
            book_start = time.time()
        
            # Pregătește datele pentru multiprocessing
            book_summary_data = {
                'chapters': chapters_with_summaries,
                'enable_criticism': enable_criticism,
                'llm_model': llm_model_name,
                'criticism_model': criticism_model_name,
                'general_prompt': get_prompt_template("general_prompt"),
                'selected_level': selected_level,
                'author_style_enabled': state.runtime_author_style_enabled,
                'author_style_prompt': (state.runtime_prompt_overrides.get("author_style_prompt") or DEFAULT_PROMPTS.get("author_style_prompt", "")),
                'language': state.runtime_language
            }
        
            # Execută în proces separat pentru a elibera memoria
            try:
                with ProcessPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(multiprocess_book_summary_task, book_summary_data)
                    book_summary = future.result(timeout=300)  # 5 minute timeout
                
            except Exception as e:
                # Fallback la execuție în procesul principal
                live_log(f"⚠️ Multiprocessing rezumat general eșuat: {e}")
                live_log("🔁 Fallback la execuție în procesul principal...")
                book_summary = generate_book_summary(chapters_with_summaries, selected_level=selected_level, enable_criticism=enable_criticism, llm_model_name=llm_model_name, criticism_model_name=criticism_model_name)
        
            book_duration = time.time() - book_start
        
            live_log(f"   ✅ Rezumat general generat în {format_time(book_duration)} "
                    f"(estimat: {format_time(estimated_book_duration)})")
        
            # ÎNREGISTRĂZĂ TIMPUL REAL pentru învățare:
            record_actual_time(estimated_book_duration, int(book_duration))
        
            log_phase("Rezumat general")
        elif gen_book_summary_checkbox:
            live_log("⏭️ Nu pot genera rezumat general - nu există capitole")
            book_summary = "⏭️ Nu s-au putut genera capitole pentru rezumat"
        else:
            live_log("⏭️ Sar peste rezumat general (dezactivat)")
            book_summary = "⏭️ Rezumat general dezactivat"

        return book_summary
