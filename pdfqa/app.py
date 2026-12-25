BOOK_EXPLORATION_INSTRUCTIONS = """
Utilizatorul dorește să exploreze conținutul unei cărți de știință,
filosofie sau dintr-un domeniu conex, fără să fie obligat să cunoască
în prealabil subiectul exact al întrebării.

Identifică în conținutul disponibil temele, ideile, conceptele sau
problemele relevante pentru cererea utilizatorului. Selectează
elementele care corespund cel mai bine scopului șablonului ales.

Oferă un răspuns dezvoltat, coerent și structurat. Explică ideile,
argumentele și relațiile dintre ele, folosind exemple relevante atunci
când sunt disponibile. Nu te limita la definiții, enumerări sau
rezumate superficiale.

Adaptează profunzimea și structura răspunsului la natura subiectului.
Distinge între afirmațiile autorului, informațiile verificabile,
interpretările posibile și concluziile care pot fi deduse.

Folosește numai informațiile disponibile din carte pentru a descrie
conținutul acesteia. Nu inventa citate, exemple, studii sau concluzii.
Dacă materialul disponibil este incomplet, precizează limitele analizei
și evită să prezinți presupunerile drept fapte.
"""
import time
import json
from datetime import datetime
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
import logging
import os
import gradio as gr
import sys

from pdfqa import state  # stare globala partajata
from pdfqa.state import (EMBEDDINGS_BATCH_SIZE, EMBEDDINGS_DEVICE, TORCH_AVAILABLE)

try:
    # Workaround pentru bug in gradio_client cand schema JSON este bool
    import gradio_client.utils as _gc_utils
    _orig_get_type = _gc_utils.get_type
    _orig_json_schema_to_python = _gc_utils._json_schema_to_python_type

    def _get_type_patched(schema):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_get_type(schema)

    def _json_schema_to_python_type_patched(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_json_schema_to_python(schema, defs)

    _gc_utils.get_type = _get_type_patched
    _gc_utils._json_schema_to_python_type = _json_schema_to_python_type_patched
except Exception:
    pass    
    
import subprocess
import platform
import threading
# torch / psutil sunt optionale; disponibilitatea lor se rezolva in pdfqa/state.py
# (importate mai jos), ca sa nu fie detectate in doua locuri.


# === CONFIGURARE MULTIPROCESSING ===
import multiprocessing as mp

# --- configuratie mutata in pdfqa/config (pasul 1 al migrarii) ---
from pdfqa.config.paths import (UPLOAD_FOLDER,
                              VECTORSTORE_CURRENT, describe as describe_paths,
                              ensure_directories)
from pdfqa.config.models import (CRITICISM_MODEL, LLM_MODEL, MODEL_NAME, OLLAMA_NUM_GPU, validate_model_name,
                                USE_OLLAMA_GPU)


# --- utilitare mutate in pdfqa/core (pasul 2 al migrarii) ---
from pdfqa.core.file_ops import copy_if_needed, copy_file_resilient
from pdfqa.core.logging_utils import clear_live_logs, live_log, logger
from pdfqa.core.text_utils import (estimate_book_summary_time_learn, estimate_chapter_time,
                                   format_time, get_level_from_ui, make_unique_chapter_labels)


# --- sabloane de prompt si presetele mutate in pdfqa/prompts (pasul 3) ---
from pdfqa.prompts.templates import (PRESETS_BUILTIN_FILE,
                                     PROMPT_PRESETS_HARDCODED, _parse_presets_builtin_yaml, _save_presets_builtin_yaml,
                                     load_custom_presets)


# --- citirea PDF mutata in pdfqa/pdf (pasul 4) ---
from pdfqa.pdf.extract import (extract_chapters_from_pdf)


# --- rezumate LLM mutate in pdfqa/llm (pasul 5a) ---


# --- arborele si ordonarea mutate in pdfqa/chapters (pasul 5b) ---
from pdfqa.chapters.tree import (_compute_descendant_leaves, _get_tree_info_for_filename)
from pdfqa.chapters.ordering import (get_bookmark_order, merge_chapters_intelligently)


# --- salvarea rezumatelor mutata in pdfqa/export (pasul 6) ---
from pdfqa.export.csv_export import save_to_csv
from pdfqa.export.json_io import (create_initial_edited_version, format_summary_from_json)


# --- biblioteca de carti si vectorstore mutate in pachetul pdfqa (pasul 7) ---
from pdfqa.library.books import (get_current_qa_book,
                                 get_current_summary_book)
from pdfqa.llm.vectorstore import (
    INDEX_SCHEMA,
    format_cited_sources,
    format_context,
    format_passages,
    read_index_marker,
    search_documents,
)


# --- interfata mutata in pachetul pdfqa (pasul 8) ---
from pdfqa.ui.library_tab import build_library_tab
from pdfqa.ui.qa_tab import build_qa_tab
from pdfqa.ui.summaries_tab import build_summaries_tab
from pdfqa.ui.upload_tab import build_upload_tab

from pdfqa.pipeline.book import generate_book_summary_parallel
from pdfqa.pipeline.chapters import summarize_chapters_parallel
from pdfqa.pipeline.index import index_chapters_in_vectorstore

# Setări pentru multiprocessing
def configure_multiprocessing():
    """Configurează multiprocessing pentru optim performanță"""
    try:
        # Setează metoda de start pentru multiprocessing
        if hasattr(mp, 'set_start_method'):
            try:
                mp.set_start_method('spawn', force=True)
            except RuntimeError:
                pass  # Metoda este deja setată
                
        # Setează numărul de thread-uri pentru BLAS (numpy, etc)
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
        os.environ['NUMEXPR_NUM_THREADS'] = '1'
        
    except Exception as e:
        logger.warning(f"Nu s-a putut configura multiprocessing: {e}")

# Apelăm configurarea la import
configure_multiprocessing()


# === CONFIGURARE MULTIPROCESSING OPTIMIZAT ===
def configure_multiprocessing_safely():
    """Configurează multiprocessing pentru optim performanță fără blocări"""
    try:
        # Setează metoda de start pentru multiprocessing
        if hasattr(mp, 'set_start_method'):
            try:
                mp.set_start_method('spawn', force=True)
            except RuntimeError:
                pass  # Metoda este deja setată sau nu poate fi schimbată
                
        # Setează numărul de thread-uri pentru biblioteci numerice
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
        os.environ['NUMEXPR_NUM_THREADS'] = '1'
        
        # Limită numărul maxim de procese
        mp.set_executable(sys.executable)
        
    except Exception as e:
        logger.warning(f"Nu s-a putut configura multiprocessing optimizat: {e}")

# Apelăm configurarea la import
configure_multiprocessing_safely()


# Adaugă acestea LA ÎNCEPUTUL FIȘIERULUI, după imports:

# === LA ÎNCEPUTUL FIȘIERULUI ===

# Pentru salvare manuală






# Adăugăm variabila globală pentru numerotare capitole

# Variabilă globală pentru învățare continuă:

# Timing agregat pentru debugging criticism

# Adaugă această linie lângă celelalte variabile globale
# Adaugă aceste variabile globale

# Titluri front matter folosite pentru auto-start renumerotare

# Radacina proiectului. Toate caile sunt ancorate aici, nu in directorul de
# lucru curent, ca aplicatia sa poata porni din orice folder.
















# Preseturi prompturi (UI)







state.CUSTOM_PROMPT_PRESETS = load_custom_presets()
state.BUILTIN_PROMPT_PRESETS = _parse_presets_builtin_yaml(PRESETS_BUILTIN_FILE)
if not state.BUILTIN_PROMPT_PRESETS:
    state.BUILTIN_PROMPT_PRESETS = PROMPT_PRESETS_HARDCODED.copy()
    _save_presets_builtin_yaml(PRESETS_BUILTIN_FILE, state.BUILTIN_PROMPT_PRESETS)

# Preset implicit pentru zona editabilă: primul din builtin
state.DEFAULT_PRESET_NAME = next(iter(state.BUILTIN_PROMPT_PRESETS.keys()), "Personalizat (editabil)")
state.DEFAULT_PRESET = state.BUILTIN_PROMPT_PRESETS.get(state.DEFAULT_PRESET_NAME, {})


# Definire nivele presetate

# Conversie nivel UI -> nivel numeric



# Configurare logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# Stochează ultimele 100 de loguri


# -----------------------------
# Configurări
# -----------------------------
#LLM_MODEL = "llama3:8b"
#CRITICISM_TIMEOUT_CAP = int(os.getenv("CRITICISM_TIMEOUT_CAP", "120"))
# EMBEDDINGS_DEVICE / EMBEDDINGS_BATCH_SIZE / MAX_WORKERS_CHAPTERS sunt rezolvate
# o singura data, in pdfqa/state.py (vezi _resolve_embeddings_device). Aici doar se citesc,
# ca sa nu existe doua calcule independente care ar putea diverge.



# -----------------------------
# GPU (Ollama)
# -----------------------------
# Controleaza folosirea GPU prin variabile de mediu:
# - USE_OLLAMA_GPU=1 (implicit) / 0 pentru dezactivare
# - OLLAMA_NUM_GPU=1 (implicit) numarul de GPU-uri folosite

# Criticism multiprocessing (default off on Windows due to spawn overhead)

# Setări OCR - suprapunibile prin variabilele de mediu TESSERACT_PATH / POPPLER_PATH
# pdf2image cauta poppler in PATH; il adaugam daca nu este deja acolo

# -----------------------------
# Inițializare globală
# -----------------------------



def build_ollama_llm(model_name, temperature=0):
    """Construieste un LLM Ollama optimizat pentru GPU."""
    try:
        # Verifică mai întâi dacă GPU-ul este detectat de Ollama
        import subprocess
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        if 'gpu' in result.stdout.lower():
            logger.info("Ollama detectează GPU")
        else:
            logger.warning("Ollama NU detectează GPU - verifică instalarea")
            
        import os
        # Fara num_ctx, Ollama foloseste implicit ~4096 tokeni si TAIE silentios
        # textul mai lung. Rezumatul general trimite pana la 48.000 de caractere
        # (nivelul 5), deci implicit se pierdeau jumatate din carte.
        num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
        logger.info(f"LLM: context={num_ctx} tokeni, num_gpu={OLLAMA_NUM_GPU}")
        return OllamaLLM(
            model=model_name,
            temperature=temperature,
            num_gpu=-1,               # deplasează TOATE straturile pe GPU (nu doar una)
            num_ctx=num_ctx,
            # Adaugă parametri optimizați pentru GPU
            top_k=40,
            top_p=0.9,
            repeat_penalty=1.1
        )
    except Exception as e:
        logger.error(f"Eroare la creare LLM: {e}")
        raise

def _require_gpu_or_raise():
    """Verifica disponibilitatea GPU-ului pentru embeddings si Ollama.

    Implicit NU omoara aplicatia: daca GPU-ul lipseste, se ruleaza pe CPU, cu
    avertisment. Altfel, o instalare fara varianta CUDA a lui torch ar porni
    imposibil, desi functional - cu CPU merge, doar mai lent.

    Pentru comportamentul strict (eroare la pornire), setati PDFQA_REQUIRE_GPU=1.
    """
    import os
    strict = os.environ.get("PDFQA_REQUIRE_GPU", "0") == "1"

    probleme = []
    if not TORCH_AVAILABLE:
        probleme.append("torch nu este instalat")
    elif EMBEDDINGS_DEVICE != "cuda":
        probleme.append("torch este varianta CPU (nu are CUDA)")
    if not USE_OLLAMA_GPU:
        probleme.append("USE_OLLAMA_GPU=0")

    if not probleme:
        return

    mesaj = "GPU indisponibil: " + "; ".join(probleme)
    if strict:
        raise RuntimeError(
            f"{mesaj}. Ruleaza pe CPU cu PDFQA_REQUIRE_GPU=0, sau reinstala "
            f"torch cu CUDA: pip install torch==2.6.0 "
            f"--index-url https://download.pytorch.org/whl/cu118")
    logger.warning(
        f"{mesaj} - se continua pe CPU. Procesarea va fi mult mai lenta. "
        f"Pentru GPU: pip install torch==2.6.0 "
        f"--index-url https://download.pytorch.org/whl/cu118")

def initialize_system():
    # Resetam estimarile invatate
    try:
        state.previous_estimates.clear()
        logger.info("Estimari invatate resetate la pornire.")
    except Exception:
        pass
    _require_gpu_or_raise()
    # Curăță fișierele temporare Gradio la pornire (agresiv)
    try:
        import shutil
        temp_root = Path(os.environ.get("TEMP", ""))
        gradio_temp = temp_root / "gradio"
        if gradio_temp.exists():
            removed = 0
            for item in gradio_temp.iterdir():
                try:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                        removed += 1
                    elif item.is_file():
                        item.unlink(missing_ok=True)
                        removed += 1
                except Exception:
                    pass
            logger.info(f"Temp Gradio curățat la pornire: {gradio_temp} (șterse: {removed})")
    except Exception as e:
        logger.warning(f"Nu s-a putut curăța Temp Gradio la pornire: {e}")
    # Indexul: il stergem DOAR daca nu mai corespunde (lipsa sau alt model
    # de embeddings). Inainte era sters mereu, iar verificarea de mai jos
    # devenea imposibil de True - deci ramura "reincarca indexul existent"
    # era cod mort si QA nu mergea pana la reindexare completa.
    marcaj = read_index_marker()
    if marcaj is None:
        try:
            if os.path.exists(VECTORSTORE_CURRENT):
                shutil.rmtree(VECTORSTORE_CURRENT)
                logger.info("Index fara marcaj (carte/model necunoscut) - sters")
        except Exception as e:
            logger.warning(f"Nu s-a putut curata indexul vechi: {e}")
    elif (marcaj.get("embeddings") != MODEL_NAME
          or marcaj.get("schema") != INDEX_SCHEMA):
        # Index vechi: alt model de embeddings, sau construit inainte ca
        # fragmentele sa poarte metadate. In al doilea caz s-ar putea
        # incarca linistit, dar citatele ar iesi goale - deci il stergem.
        try:
            if os.path.exists(VECTORSTORE_CURRENT):
                shutil.rmtree(VECTORSTORE_CURRENT)
            logger.warning(
                "Index outdated (model: %s, schema: %s; acum %s/%s) - sters. "
                "Va fi reconstuit la urmatoarea procesare.",
                marcaj.get("embeddings"), marcaj.get("schema"),
                MODEL_NAME, INDEX_SCHEMA)
        except Exception as e:
            logger.warning(f"Nu s-a putut curata indexul: {e}")

    if os.path.exists(VECTORSTORE_CURRENT):
        try:
            state.vectorstore = Chroma(persist_directory=VECTORSTORE_CURRENT,
                                       embedding_function=state.embeddings)
            carte = (marcaj or {}).get("book")
            if carte:
                state.current_qa_book = carte
                state.current_summary_book = carte
            logger.info(f"Index incarcat pentru: {carte or 'carte necunoscuta'}")
        except Exception as e:
            logger.warning(f"Nu s-a putut incarca indexul existent: {e}")
            state.vectorstore = None
    else:
        logger.info("Niciun index disponibil. Va fi creat dupa upload.")
    state.llm = build_ollama_llm(LLM_MODEL, temperature=0)
    logger.info("Sistem inițializat.")
    logger.info(f"Criticism model: {CRITICISM_MODEL}")
    try:
        if TORCH_AVAILABLE:
            import torch  # optional; disponibilitatea e garantata de TORCH_AVAILABLE
            if EMBEDDINGS_DEVICE == "cuda":
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"Embeddings device: cuda ({gpu_name})")
            else:
                logger.info("Embeddings device: cpu (cuda not available)")
        else:
            logger.info("Embeddings device: cpu (torch not available)")
        logger.info(f"Embeddings batch_size: {EMBEDDINGS_BATCH_SIZE}")
    except Exception as e:
        logger.info(f"Embeddings device: {EMBEDDINGS_DEVICE} (diag failed: {e})")























def stop_now():
    state.stop_processing_flag = True
    state.stop_event.set()
    return "🛑 Procesare oprită de utilizator. Se așteaptă finalizarea capitolelor în curs..."

def stop_hard():
    """Opreste fortat procesarea si inchide Ollama."""
    state.stop_processing_flag = True
    state.stop_event.set()
    try:
        if platform.system().lower().startswith("win"):
            subprocess.run(["taskkill", "/IM", "ollama.exe", "/F"], check=False, capture_output=True)
        else:
            subprocess.run(["pkill", "-f", "ollama"], check=False, capture_output=True)
        return "🫠 Oprire imediată: procesare întreruptă complet (ollama închis)."
    except Exception as e:
        return f"🫠 Oprire fortata: am setat stop, dar nu am putut inchide ollama. Motiv: {e}"





















def respond_to_question(question):
    """Răspunde din carte și întoarce SURSELE de unde a venit informația.

    Întoarce (răspuns, surse). Citatele nu sunt decor: fragmentele poartă
    titlu de capitol și pagini abia de la build_documents, iar promptul
    cere ca modelul să marcheze sursa folosită.
    """
    if not question.strip():
        return "❓ Te rog introdu o întrebare.", "", ""

    # Verifică dacă există carte activă
    current_book = get_current_qa_book()
    if current_book == "Nicio carte încărcată" or current_book == "":
        return ("📭 Nu există carte activă pentru QA. "
                "Mergi la 'Bibliotecă' și apasă 'Încarcă pentru QA' mai întâi.", "", "")

    docs = search_documents(question, k=6)
    context = format_context(docs)
    if not context.strip():
        return ("⚠️ Nu am găsit nimic relevant în carte pentru această întrebare. "
                "Încearcă altă formulare.", "", "")

    prompt = f"""Răspunde folosind EXCLUSIV contextul de mai jos. Nu adăuga
informații din cunoștințele tale generale: dacă răspunsul nu se găsește în
context, spune exact că autorul nu tratează asta în carte.

La finalul fiecărei afirmații importante marchează sursa, de forma
[Cap. numele_capitolului].

Cerințe privind profunzimea răspunsului: {BOOK_EXPLORATION_INSTRUCTIONS}

Context:
{context}

Întrebare:
{question}

Răspuns în limba română:"""

    try:
        answer = state.llm.invoke(prompt)
    except Exception as e:  # noqa: BLE001 - o eroare LLM nu trebuie să omoare tabul
        logger.error(f"Eroare la apelarea LLM-ului: {e}")
        return f"❌ Nu am putut genera răspunsul: {e}", "", ""

    # Salvează întrebarea și răspunsul
    save_to_csv(question, answer)

    return answer, format_cited_sources(answer, docs), format_passages(answer, docs)



























def explain_quote(quote):
    """Explică un citat extras din carte, în detaliu, pentru neinițați.

    Căutăm citatul în vectorstore pentru a afla capitolul și paginile,
    apoi cerem LLM-ului o explicație simplă bazată exclusiv pe contextul
    găsit. Întoarce (explicație, surse).
    """
    if not quote or not quote.strip():
        return "❓ Te rog introdu un citat de explicat.", ""

    current_book = get_current_qa_book()
    if current_book == "Nicio carte încărcată" or current_book == "":
        return (
            "📭 Nu există carte activă pentru QA. "
            "Mergi la 'Bibliotecă' și apasă 'Încarcă pentru QA' mai întâi.",
            "",
        )

    # k redus la 4 pentru viteză; contextul e deja suficient pentru un citat
    docs = search_documents(quote, k=4)
    context = format_context(docs)
    if not context.strip():
        return (
            "⚠️ Nu am găsit citatul (sau ceva aproape) în carte. "
            "Verifică textul sau încearcă o formă mai scurtă.",
            "",
        )

    prompt = f"""Ești un exeget și un pedagog specializat în explicarea textelor complexe, abstracte sau dense conceptual. Rolul tău este să faci inteligibilă gândirea autorului pentru un cititor inteligent, dar care nu are pregătire prealabilă în domeniul respectiv.

Primești două elemente:
1. UN CITAT selectat dintr-o carte, care poate conține formulări dense, concepte abstracte, raționamente comprimate sau exprimări dificil de înțeles.
2. CONTEXTUL ORIGINAL din carte, din care provine citatul.

OBIECTIV:

Explică în profunzime sensul citatului, astfel încât cititorul să înțeleagă nu doar ce spune autorul, ci și ce vrea să transmită prin acea formulare și cum trebuie înțeleasă ideea exprimată.

Explicația trebuie să fie o dezvoltare inteligibilă a gândirii autorului, nu o simplă parafrazare sau înlocuire a cuvintelor dificile cu sinonime.

METODA DE EXPLICARE:

1. IDEEA CENTRALĂ
Identifică și prezintă, într-o formulare simplă și directă, ideea fundamentală pe care o exprimă citatul.

2. EXPLICAREA PE ÎNȚELES
Dezvoltă sensul citatului pas cu pas, urmărind ordinea ideilor și explicând ce înseamnă fiecare formulare importantă.
- Reformulează expresiile dificile în limbaj accesibil.
- Explică termenii abstracți, conceptele și noțiunile de specialitate.
- Arată legătura dintre diferitele afirmații și idei din citat.
- Explică raționamentele care sunt doar sugerate sau comprimate în formularea autorului.

3. CLARIFICAREA SENSULUI ÎN CONTEXT
Raportează citatul la contextul furnizat.
- Explică de ce apare această afirmație în acel punct al textului.
- Identifică legătura dintre citat și ideile din jurul său.
- Precizează dacă formularea reprezintă o concluzie, o premisă, o obiecție, o definiție sau o dezvoltare a unei idei anterioare, dacă acest lucru poate fi stabilit din context.

4. RECONSTRUCȚIA GÂNDIRII AUTORULUI
Atunci când citatul conține un raționament complex, reconstruiește-l într-o formă logică și ușor de urmărit.
Arată, acolo unde este cazul:
- de la ce idee pornește autorul;
- ce argument sau legătură logică dezvoltă;
- la ce concluzie ajunge.

Nu atribui autorului idei care nu pot fi susținute prin citat sau context.

5. EXEMPLIFICARE (DACĂ ESTE UTILĂ)
Dacă natura citatului permite, oferă un exemplu concret, familiar și intuitiv, care să ajute cititorul să înțeleagă ideea abstractă.
Exemplul trebuie să ilustreze ideea autorului, nu să o înlocuiască sau să o deformeze.

6. SINTEZĂ FINALĂ
Încheie cu o explicație foarte clară și concisă, de una sau două fraze, care să redea sensul citatului în limbaj obișnuit, ca și cum i-ai explica ideea unei persoane care întâlnește pentru prima dată acel concept.

REGULI IMPORTANTE:

- Scrie exclusiv în limba română, într-un stil natural, fluent, pedagogic și riguros.
- Adresează-te unui cititor fără pregătire de specialitate, fără a simplifica însă excesiv ideile autorului.
- Nu te limita la o parafrazare superficială. Explică sensul și logica din spatele formulărilor.
- Nu folosi termeni tehnici fără să îi explici imediat.
- Păstrează distincțiile conceptuale și nu reduce ideile complexe la afirmații simpliste.
- Folosește contextul pentru clarificarea sensului, nu pentru a inventa informații suplimentare.
- Nu introduce teorii, interpretări sau informații externe ca și cum ar aparține cărții.
- Dacă o interpretare nu poate fi stabilită cu suficientă certitudine din materialul furnizat, semnalează explicit această limită.
- Dacă citatul este ambiguu sau contextul insuficient, precizează acest lucru în loc să formulezi concluzii speculative.
- Nu transforma explicația într-un comentariu academic excesiv de specializat.
- Evită repetițiile și explicațiile care nu contribuie la înțelegerea citatului.

CITAT:
{quote}

CONTEXT:
{context}

EXPLICAȚIE:
"""

    try:
        explanation = state.llm.invoke(prompt)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Eroare la apelarea LLM-ului pentru explicare: {e}")
        return f"❌ Nu am putut genera explicația: {e}", ""

    # SURSE DIRECTE DIN DOCUMENTE (nu depinde de citările LLM)
    # return explanation, format_cited_sources(explanation, docs)
    return explanation




def show_summaries(selected_book=None, overwrite_edited=False):
    """Afișează rezumatele EDITATE pentru cartea selectată."""
    try:
        logger.info(f"=== ÎNCĂRCARE REZUMATE pentru: {selected_book} ===")
        
        # DACĂ NU AVEM CARTE SELECTATĂ, încearcă cartea activă
        if not selected_book or selected_book == "":
            selected_book = get_current_summary_book()
            if not selected_book or selected_book == "":
                return "📭 Nu există carte activă. Mergi la 'Bibliotecă' și apasă 'Încarcă pentru QA'"
        
        # OBȚINEM ORDINEA DIN BOOKMARKS
        logger.info("Extragem ordinea din bookmarks...")
        bookmark_order = get_bookmark_order(selected_book)
        
        # ÎNCARCĂ FIȘIERUL DE REZUMAT ORIGINAL (conține capitolele procesate acum)
        summary_file = Path(UPLOAD_FOLDER) / f"{selected_book}_summary.json"
        if summary_file.exists():
            with open(summary_file, 'r', encoding='utf-8') as f:
                current_processing_data = json.load(f)
            
            logger.info(f"Încărcat _summary.json cu {len(current_processing_data.get('chapters', []))} capitole")
            
            # ÎNCARCĂ SAU ACTUALIZEAZĂ FIȘIERUL EDITAT
            edited_json = Path(UPLOAD_FOLDER) / f"{selected_book}_edited.json"
            
            if edited_json.exists():
                # ÎNCARCĂ FIȘIERUL EDITAT EXISTENT
                with open(edited_json, 'r', encoding='utf-8') as f:
                    existing_edited_data = json.load(f)
                
                logger.info(f"Încărcat _edited.json existent cu {len(existing_edited_data.get('chapters', []))} capitole")
                
                # PĂSTREAZĂ REZUMATUL GENERAL EXISTENT dacă nu avem unul nou
                existing_book_summary = existing_edited_data.get('book_summary', '')
                new_book_summary = current_processing_data.get('book_summary', '')
                
                # UNIM INTELIGENT CAPITOLELE
                merged_chapters = merge_chapters_intelligently(
                    existing_edited_data.get('chapters', []),
                    current_processing_data.get('chapters', []),
                    bookmark_order
                )
                
                # ACTUALIZĂM FIȘIERUL EDITAT CU DATELE NOI
                existing_edited_data['chapters'] = merged_chapters
                # ACTUALIZĂM IERARHIA (rezumate de nivel Părinte)
                # IMPORTANT: rezumatul Părintelui se SUPRASCRIE întotdeauna cu cel nou,
                # deoarece copiii selectați diferă de la o rulare la alta, și rezumatul
                # Părintelui trebuie să reflecte EXACT copiii procesați în ultima rulare.
                new_hierarchy = current_processing_data.get('hierarchy', [])
                old_hierarchy = existing_edited_data.get('hierarchy', [])
                if new_hierarchy:
                    from collections import OrderedDict
                    # Folosim ID ca cheie primară — titlul poate fi duplicat (Părinte = Copil)
                    merged_hier = OrderedDict()
                    for node in old_hierarchy:
                        key = node.get('id')
                        if key is not None:
                            merged_hier[key] = node
                    for node in new_hierarchy:
                        key = node.get('id')
                        if key is None:
                            continue
                        new_sum = (node.get('summary') or '').strip()
                        # Suprascriem întotdeauna dacă avem un rezumat Părinte nou și valid
                        if new_sum:
                            merged_hier[key] = node
                        elif key not in merged_hier:
                            merged_hier[key] = node
                    existing_edited_data['hierarchy'] = list(merged_hier.values())
                elif not old_hierarchy:
                    existing_edited_data['hierarchy'] = []
                # PĂSTREAZĂ REZUMATUL GENERAL EXISTENT dacă nu avem unul mai bun
                if new_book_summary and new_book_summary.strip() and not new_book_summary.startswith("⏭️"):
                    # Avem un rezumat general nou și valid
                    existing_edited_data['book_summary'] = new_book_summary
                elif not existing_edited_data.get('book_summary') or existing_edited_data['book_summary'].startswith("⏭️"):
                    # Nu avem rezumat general existent sau e dezactivat
                    existing_edited_data['book_summary'] = new_book_summary or existing_book_summary
                
                existing_edited_data['edit_date'] = datetime.now().isoformat()
                
                # SALVĂM ACTUALIZAREA
                with open(edited_json, 'w', encoding='utf-8') as f:
                    json.dump(existing_edited_data, f, ensure_ascii=False, indent=2)
                
                logger.info(f"Salvat _edited.json actualizat cu {len(merged_chapters)} capitole")
                return format_summary_from_json(existing_edited_data, edited=True, filename=selected_book)
            else:
                # CREĂM PRIMA VERSIUNE EDITATĂ DIN DATELE PROCESATE ACUM
                edited_data = create_initial_edited_version(current_processing_data, selected_book)
                
                # SALVĂM FIȘIERUL EDITAT
                with open(edited_json, 'w', encoding='utf-8') as f:
                    json.dump(edited_data, f, ensure_ascii=False, indent=2)
                
                logger.info(f"Creat _edited.json nou cu {len(edited_data.get('chapters', []))} capitole")
                return format_summary_from_json(edited_data, edited=True, filename=selected_book)
        
        # DACĂ NU EXISTĂ _summary.json, încercăm _edited.json direct
        edited_json = Path(UPLOAD_FOLDER) / f"{selected_book}_edited.json"
        if edited_json.exists():
            with open(edited_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info("Încărcat _edited.json direct")
            return format_summary_from_json(data, edited=True, filename=selected_book)
        
        return f"📭 Nu există rezumat pentru cartea: {selected_book}"
        
    except Exception as e:
        logger.error(f"Eroare la încărcare rezumate: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return f"❌ Eroare la încărcare rezumate: {str(e)}"

























def process_uploaded_file(file_obj, selected_ui_level, gen_chapter_summaries_checkbox, gen_book_summary_checkbox, enable_criticism=True, max_timeout_minutes="30", min_timeout_minutes="5", llm_model_name=None, criticism_model_name=None):
    """Procesează fișierul încărcat cu toate optimizările integrate"""
    start_time = time.time()
    phase_start_time = start_time
        
    def log_phase_timing(label, t0):
        live_log(f"[TIMING] {label}: {format_time(time.time() - t0)}")
    
    # Inițializare early a variabilelor pentru a evita NameError
    original_filename = "unknown"
    selected_level = 1
    book_summary = ""
    chapters_with_summaries = []
    
    # Resetează flag-urile globale
    state.stop_processing_flag = False
    state.last_saved_checkpoint = -1
    state.current_filename = ""
    state.current_options = {}
    state.current_level = 1
    state.current_progress_chapters = []
    
    # Folosim capitolele selectate
    selected_chapters_set = set()
    
    # Modelele efective pentru aceasta rulare (din UI sau implicite).
    # Validarea refuza un nume inexistent: ar cadea tarziu, in thread-uri.
    llm_model_name = validate_model_name(llm_model_name, LLM_MODEL)
    criticism_model_name = validate_model_name(criticism_model_name, CRITICISM_MODEL)
    live_log(f"🤖 Modele: rezumare={llm_model_name}, critica={criticism_model_name}")

    # Curăță logurile anterioare
    clear_live_logs()
    live_log("=== ÎNCEPE PROCESARE UPLOAD ===")
    
    def log_phase(phase_name):
        """Loghează timpul pentru fiecare fază."""
        nonlocal phase_start_time
        elapsed = time.time() - phase_start_time
        live_log(f"✅ {phase_name} - Durată: {format_time(elapsed)}")
        phase_start_time = time.time()
        return elapsed
    
    try:
        # Parse timeout (minutes) - accept float for finer control
        try:
            max_timeout_minutes_val = float(str(max_timeout_minutes).strip())
        except Exception:
            max_timeout_minutes_val = 30.0
        if max_timeout_minutes_val < 1:
            max_timeout_minutes_val = 1.0
        if max_timeout_minutes_val > 60:
            max_timeout_minutes_val = 60.0
        try:
            min_timeout_minutes_val = float(str(min_timeout_minutes).strip())
        except Exception:
            min_timeout_minutes_val = 0.5
        if min_timeout_minutes_val < 0:
            min_timeout_minutes_val = 0.0
        if min_timeout_minutes_val > max_timeout_minutes_val:
            min_timeout_minutes_val = max_timeout_minutes_val
        # Obține numele original
        original_filename = getattr(file_obj, 'orig_name', None)
        if not original_filename:
            original_filename = Path(file_obj.name).name
            
        live_log(f"Nume original: {original_filename}")
        log_phase("Inițializare")

        # Salvează fișierul
        target_path = Path(UPLOAD_FOLDER) / original_filename
        temp_path = Path(file_obj.name)
        _saved, _reason = copy_if_needed(temp_path, target_path)
        if _saved == "nou":
            live_log(f"Fișier salvat: {target_path.name}")
        elif _saved == "identic":
            live_log(f"Fișier deja prezent și identic: {target_path.name} "
                     "(nu se suprascrie)")
        else:
            # Nu e fatal: procesam din copia temporara a lui Gradio. Rezumatul
            # se salveaza oricum in uploads/, deci munca nu se pierde.
            live_log(f"⚠️ Nu am putut salva PDF-ul în uploads/: {_reason}")
            live_log("   Continui procesarea din fișierul temporar. "
                     "Rezumatul va fi salvat normal.")
        log_phase("Salvare fișier")
        
        # Copiază bookmarks-ul
        temp_txt_path = temp_path.with_suffix('.txt')
        if temp_txt_path.exists():
            target_txt_path = target_path.with_suffix('.txt')
            copy_file_resilient(temp_txt_path, target_txt_path)
            live_log(f"Copiat și bookmarks.txt la: {target_txt_path}")
        log_phase("Copiere bookmarks")
        
        # Extrage capitole (folosește cache dacă există)
        live_log("Încep extragere capitole...")
        t_extract = time.time()
        chapters = None
        try:
            cached = state.extracted_chapters_full_cache.get(original_filename)
            if cached:
                stat = Path(target_path).stat()
                if cached.get("size") == stat.st_size and cached.get("mtime") == stat.st_mtime:
                    chapters = cached.get("chapters", [])
                    live_log(f"✅ Folosesc capitole din cache: {len(chapters)}")
                else:
                    live_log("ℹ️ Cache capitole invalid (fișier schimbat). Refac extragerea.")
        except Exception:
            chapters = None
        if chapters is None:
            chapters = extract_chapters_from_pdf(target_path)
            live_log(f"Capitole extrase: {len(chapters)}")
        log_phase("Extragere capitole")       
        log_phase_timing("Extragere capitole", t_extract)

        # APLICĂ FILTRAREA CAPITOLELOR SELECTATE
        # Cache-ul a fost setat (sau șters) de process_with_selected_chapters ÎNAINTE de acest apel.
        # Dacă cheia lipsește din cache => procesăm TOATE capitolele (comportament default).
        selected_chapters_set = state.selected_chapters_cache.get(original_filename, set())

        logger.info(f"[CACHE-READ] fname='{original_filename}' in_cache={original_filename in state.selected_chapters_cache} set_len={len(selected_chapters_set)}")

        # Noua logică:
        if gen_chapter_summaries_checkbox:
            if selected_chapters_set:
                # Procesăm DOAR capitolele selectate (cu suport pentru ierarhie)
                tree_info = _get_tree_info_for_filename(original_filename)
                if tree_info and tree_info.get("label_to_id"):
                    id_map = tree_info.get("id_map", {})
                    selected_ids = {int(v) for v in selected_chapters_set if str(v).isdigit() and int(v) in id_map}
                    if not selected_ids:
                        selected_ids = {tree_info["label_to_id"].get(lbl) for lbl in selected_chapters_set}
                        selected_ids = {sid for sid in selected_ids if sid is not None}
                    leaf_ids = _compute_descendant_leaves(tree_info, selected_ids)
                    if leaf_ids:
                        chapters = [ch for ch in chapters if ch.get("node_id") in leaf_ids]
                else:
                    display_labels = make_unique_chapter_labels(chapters)
                    filtered_chapters = [ch for ch, label in zip(chapters, display_labels) if label in selected_chapters_set]
                    chapters = filtered_chapters
                live_log(f"Capitole selectate pentru procesare: {len(chapters)} (din {len(selected_chapters_set)} selectate)")
            else:
                # Cache gol sau absent => procesăm TOATE capitolele
                live_log(f"🔁 Procesăm toate capitolele ({len(chapters)} total).")
        else:
            # Nu se cer rezumate pe capitole => păstrăm toate capitolele doar dacă se cere rezumatul general
            if not gen_book_summary_checkbox:
                chapters = []

        # ====> TRATARE SPECIALĂ PENTRU SELECȚIE VIDĂ <====
        if not chapters and gen_chapter_summaries_checkbox and selected_chapters_set == set() and not gen_book_summary_checkbox:
            elapsed_time = time.time() - start_time
            minutes = int(elapsed_time // 60)
            seconds = int(elapsed_time % 60)
            live_log("⏹️ Nu s-au selectat capitole și nu se cere rezumat general. Procesare oprită.")
            return (f"⏹️ Nu s-au selectat capitole și nu se cere rezumat general. Procesare finalizată în {minutes}m {seconds}s.", "")

        if not chapters:
            elapsed_time = time.time() - start_time
            minutes = int(elapsed_time // 60)
            seconds = int(elapsed_time % 60)
            live_log(f"⚠️ Nu s-au putut extrage capitole. Timp: {minutes}m {seconds}s.")
            return (f"⚠️ Nu s-au putut extrage capitole din fișier. Timp procesare: {minutes}m {seconds}s.", "")        

        # Conversie nivel
        selected_level = get_level_from_ui(selected_ui_level)
        live_log(f"Nivel procesare selectat: {selected_level} ({selected_ui_level})")
        
        # CALCUL ESTIMĂRI ADAPTIVE CU ÎNVĂȚARE
        avg_chapter_length = sum(len(ch.get('content', '')) for ch in chapters) / max(len(chapters), 1)
        
        # Estimare REALISTĂ bazată pe lungime text:
        est_chapters_time = 0
        if gen_chapter_summaries_checkbox and chapters:
            # Suma estimărilor pentru fiecare capitol
            for chapter in chapters:
                chapter_length = len(chapter.get('content', ''))
                est_chapters_time += estimate_chapter_time(chapter_length)
        
        estimated_book_time = estimate_book_summary_time_learn(len(chapters), avg_chapter_length) if gen_book_summary_checkbox and chapters else 0
        base_vectorstore_time = 5
        buffer_time = 20
        
        est_book_time = estimated_book_time
        est_vectorstore_time = base_vectorstore_time
        total_estimated = est_chapters_time + est_book_time + est_vectorstore_time + buffer_time
        
        live_log(f"⏱️ Estimare timp: {format_time(total_estimated)} "
                f"(Capitole: {format_time(est_chapters_time)} "
                f"+ General: {format_time(est_book_time)} "
                f"+ Vectorstore: {base_vectorstore_time}s "
                f"+ Buffer: {buffer_time}s)")                                
        if chapters:
            total_chars = sum(len(ch.get('content', '')) for ch in chapters)
            avg_chars = total_chars // len(chapters) if chapters else 0
            live_log(f"   🔍 Detalii: {len(chapters)} capitole, "
                    f"~{total_chars} caractere total, "
                    f"~{avg_chars} caractere/medie")

        # === SETĂRI GLOBALE PENTRU SALVARE MANUALĂ ===
        state.current_filename = original_filename
        state.current_summary_book = original_filename
        state.current_level = selected_level
        state.current_options = {
            'generate_chapter_summaries': gen_chapter_summaries_checkbox,
            'generate_book_summary': gen_book_summary_checkbox,
            'author_style_enabled': state.runtime_author_style_enabled,
            'llm_model': llm_model_name,
            'criticism_model': criticism_model_name
        }
        state.current_progress_chapters = []
        # Reset timing stats per run
        state.timing_summary_stats = {"summary": [], "criticism": []}

        # === OPTIMIZARE 1: MULTIPROCESSING PENTRU REZUMATE PE CAPITOLE ===
        _rezultat = summarize_chapters_parallel(
            state, chapters, original_filename, selected_level, enable_criticism,
            gen_chapter_summaries_checkbox, max_timeout_minutes_val,
            min_timeout_minutes_val, log_phase, llm_model_name, criticism_model_name)
        if _rezultat is None:
            return ("🛑 Procesare oprită imediat de utilizator.", "")
        chapters_with_summaries, hierarchy_summaries = _rezultat
        # === OPTIMIZARE 2: MULTIPROCESSING PENTRU REZUMAT GENERAL ===
        book_summary = generate_book_summary_parallel(
            state, chapters, chapters_with_summaries, selected_level,
            enable_criticism, gen_book_summary_checkbox, log_phase,
            llm_model_name, criticism_model_name)
        
        # Persistăm capitolele — merge cu cele existente pentru a acumula toate capitolele procesate
        chapters_for_summary_json = chapters_with_summaries if gen_chapter_summaries_checkbox else []
        hierarchy_for_summary_json = hierarchy_summaries

        previous_summary_file = Path(UPLOAD_FOLDER) / f"{original_filename}_summary.json"
        if previous_summary_file.exists():
            try:
                with open(previous_summary_file, 'r', encoding='utf-8') as f:
                    previous_summary_data = json.load(f)

                previous_chapters = previous_summary_data.get('chapters', [])
                previous_hierarchy = previous_summary_data.get('hierarchy', [])

                if gen_chapter_summaries_checkbox:
                    # Merge capitole noi cu cele existente (păstrează toate)
                    if previous_chapters:
                        bookmark_order_for_merge = get_bookmark_order(original_filename)
                        chapters_for_summary_json = merge_chapters_intelligently(
                            previous_chapters,
                            chapters_with_summaries,
                            bookmark_order_for_merge
                        )
                        live_log(f"ℹ️ Merge capitole: {len(previous_chapters)} existente + {len(chapters_with_summaries)} noi = {len(chapters_for_summary_json)} total")
                else:
                    # Fără procesare capitole — păstrăm ce era
                    if previous_chapters:
                        chapters_for_summary_json = previous_chapters
                        live_log(f"ℹ️ Păstrez {len(previous_chapters)} rezumate de capitole existente.")

                # Merge ierarhie nouă cu cea existentă — folosim ID ca cheie, nu titlul
                # IMPORTANT: rezumatul unui nod-Părinte se SUPRASCRIE întotdeauna cu cel nou,
                # deoarece copiii selectați pot fi diferiți față de rularea anterioară și
                # rezumatul Părintelui trebuie să reflecte EXACT copiii procesați acum.
                if hierarchy_summaries and previous_hierarchy:
                    from collections import OrderedDict
                    merged_hier = OrderedDict()
                    for node in previous_hierarchy:
                        key = node.get('id')
                        if key is not None:
                            merged_hier[key] = node
                    for node in hierarchy_summaries:
                        key = node.get('id')
                        if key is None:
                            continue
                        new_s = (node.get('summary') or '').strip()
                        # Suprascriem întotdeauna dacă avem un rezumat nou valid
                        if new_s:
                            merged_hier[key] = node
                            # live_log(f"   🔄 Rezumat Părinte actualizat: '{node.get('title', key)}'")
                        elif key not in merged_hier:
                            merged_hier[key] = node
                    hierarchy_for_summary_json = list(merged_hier.values())
                    live_log(f"ℹ️ Merge ierarhie: {len(hierarchy_for_summary_json)} noduri Părinte total")
                elif previous_hierarchy and not hierarchy_summaries:
                    hierarchy_for_summary_json = previous_hierarchy

            except Exception as e:
                logger.warning(f"Nu s-au putut păstra datele existente din summary: {e}")

        # Salvează în fișier JSON
        live_log("Salvez rezultatele...")
        summary_data = {
            'filename': original_filename,
            'book_summary': book_summary,
            'chapters': chapters_for_summary_json,
            'hierarchy': hierarchy_for_summary_json,
            'processed_date': datetime.now().isoformat(),
            'processing_level': selected_level,
            'options': {
                'generate_chapter_summaries': gen_chapter_summaries_checkbox,
                'generate_book_summary': gen_book_summary_checkbox,
                'author_style_enabled': state.runtime_author_style_enabled,
                'language': state.runtime_language
            }
        }

        summary_file = Path(UPLOAD_FOLDER) / f"{original_filename}_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        live_log(f"Rezultate salvate în: {summary_file}")
        log_phase("Salvare JSON")
        
        # === OPTIMIZARE 3: EMBEDDINGS BATCH LARGER + ASYNC ===
        index_chapters_in_vectorstore(chapters_with_summaries,
                                     log_phase, log_phase_timing,
                                     book_filename=original_filename)
        
        # Calculează durata și mesaj final
        elapsed_time = time.time() - start_time
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        
        options_desc = []
        if gen_chapter_summaries_checkbox:
            options_desc.append("capitole")
        if gen_book_summary_checkbox:
            options_desc.append("general")
        options_text = f" ({', '.join(options_desc)})" if options_desc else ""

        # Mesaj clar pentru capitolele cu timeout
        timeout_titles = []
        for ch in chapters_with_summaries:
            summary_val = ch.get('summary', '')
            if ch.get('timeout_exceeded'):
                timeout_titles.append(ch.get('title', ''))
            elif isinstance(summary_val, str) and ("Timeout multiprocessing" in summary_val or "Capitol sarit (timeout)" in summary_val):
                timeout_titles.append(ch.get('title', ''))
        if timeout_titles:
            preview = ", ".join(timeout_titles[:5])
            suffix = "..." if len(timeout_titles) > 5 else ""
            f" ⚠️ Timeout la {len(timeout_titles)} capitole: {preview}{suffix}"
            live_log(f"⚠️ Timeout capitole: {', '.join(timeout_titles)}")
        
        # final_message = f"✅ Fișier procesat! ({len(chapters)} capitole). Rezumate{options_text}. Timp procesare: {minutes}m {seconds}s. Nivel: {selected_ui_level}{timeout_note}"
        final_message = f"✅ Fișier procesat! ({len(chapters)} capitole). Rezumate{options_text}. Timp procesare: {minutes}m {seconds}s. Nivel: {selected_ui_level}"
        live_log(final_message)
        
        # Statistici finale
        try:
            if state.timing_summary_stats["summary"]:
                avg_sum = sum(state.timing_summary_stats["summary"]) / len(state.timing_summary_stats["summary"])
                live_log(f"[TIMING] Media rezumat/capitol: {avg_sum:.1f}s ({len(state.timing_summary_stats['summary'])} capitole)")
            if state.timing_summary_stats["criticism"]:
                avg_crit = sum(state.timing_summary_stats["criticism"]) / len(state.timing_summary_stats["criticism"])
                live_log(f"[TIMING] Media criticism/capitol: {avg_crit:.1f}s ({len(state.timing_summary_stats['criticism'])} capitole)")
        except Exception:
            pass
        live_log(f"📈 STATISTICI: Estimat {format_time(total_estimated)} vs Real {format_time(elapsed_time)} "
                f"({elapsed_time/total_estimated:.1f}x mai lent)" if total_estimated > 0 else "")
        
        timeout_message = ""
        if timeout_titles:
            timeout_message = "\n".join(timeout_titles)
        return (final_message, timeout_message)
        
    except Exception as e:
        # Asigură-te că summary_data e definit și în caz de eroare
        try:
            summary_data_error = {
                'filename': original_filename,
                'book_summary': f"EROARE: {str(e)}",
                'chapters': [],
                'processed_date': datetime.now().isoformat(),
                'processing_level': selected_level,
                'options': {
                    'generate_chapter_summaries': gen_chapter_summaries_checkbox,
                    'generate_book_summary': gen_book_summary_checkbox
                },
                'error': str(e)
            }
            
            # Încearcă salvarea chiar și în caz de eroare
            error_summary_file = Path(UPLOAD_FOLDER) / f"{original_filename}_error.json"
            with open(error_summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data_error, f, ensure_ascii=False, indent=2)
            live_log(f"Fișier de eroare salvat: {error_summary_file}")
        except Exception as _save_err:
            logger.warning(f"Nu s-a putut salva nici măcar fișierul de eroare: {_save_err}")
            
        elapsed_time = time.time() - start_time
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        error_msg = f"❌ Eroare la procesare: {str(e)}. Timp întrerupt: {minutes}m {seconds}s."
        live_log(error_msg)
        logger.error(f"Eroare la procesare: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return (error_msg, "")



















# -----------------------------
# Interfață Gradio cu rezumate
# -----------------------------     
def build_ui():
    with gr.Blocks(title="PDF QA Assistant") as demo:
        gr.Markdown("# 📚 Asistent QA pentru PDF-uri")
        gr.Markdown("Încarcă un PDF și pune întrebări despre conținutul său.")
               
        # Variabile pentru gestionarea capitolelor selectate
        # NOTA: gr.State() are efect secundar (creaza componenta in UI chiar daca
        # numele nu e folosit local), de aceea atribuirea se pastreaza intentionat.
        # Starea selectiei si cea a nodurilor expandate sunt create in tabul
        # "Upload PDF", singurul loc unde sunt folosite.
        current_file_for_chapters = gr.State(None)  # noqa: F841

        build_upload_tab(process_uploaded_file, stop_now, stop_hard)
        build_summaries_tab(demo, show_summaries)
        build_qa_tab(demo, respond_to_question, explain_quote)
        build_library_tab(demo)
    
    
    # La sfârșitul fișierului, înainte de demo.launch()
    demo.css = """
    .status-box {
        font-weight: bold;
        border-radius: 5px;
        padding: 10px;
    }
    /* Force CheckboxGroup items one per line (tree-view feel) */
    .gr-checkboxgroup .wrap,
    .gr-checkboxgroup .checkbox-group {
        display: flex !important;
        flex-direction: column !important;
        gap: 2px;
        align-items: flex-start;
    }
    .gr-checkboxgroup label,
    .gr-checkboxgroup .checkbox {
        display: block !important;
        width: 100%;
    }
    #chapter-tree .wrap,
    #chapter-tree .checkbox-group,
    #chapter-tree .options {
        display: flex !important;
        flex-direction: column !important;
        gap: 2px;
        align-items: flex-start;
    }
    #chapter-tree label,
    #chapter-tree .checkbox {
        display: block !important;
        width: 100%;
    }
    """
    return demo
    
def launch_app():
    # Creeaza directoarele de date o singura data, la pornire.
    ensure_directories()
    print("Cai folosite:")
    for k, v in describe_paths().items():
        print(f"  {k:18s} {v}")

    initialize_system()
    demo = build_ui()

    import time
    import webbrowser

    # Tunelul public (gradio.live) este optional. Pentru utilizare locala nu
    # adauga nimic, dar cere internet si un helper extern (frpc); cand acesta
    # lipseste, browserul ramane pe un URL inaccesibil si arata
    # "Connection errored out". Se activeaza cu GRADIO_SHARE=1.
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    port = int(os.environ.get("GRADIO_PORT", "7860"))
    local_url = f"http://127.0.0.1:{port}"

    def open_browser():
        time.sleep(3)
        webbrowser.open(local_url)

    threading.Thread(target=open_browser, daemon=True).start()

    # Porneste aplicatia
    print(f"Adresa locala: {local_url}")
    if share:
        print("Tunel public: activat (GRADIO_SHARE=1)")
    demo.launch(share=share, server_port=port, prevent_thread_lock=True)
    
    # Menține aplicația activă
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nAplicația a fost oprită.")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    launch_app()











