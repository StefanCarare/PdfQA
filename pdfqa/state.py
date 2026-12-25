"""Starea globala a aplicatiei.

Aici traiesc flag-urile de oprire, cache-urile de capitole, presetele active si
obiectele de lunga durata (embeddings, vectorstore, llm). Monolitul acceseaza
totul prin `state.<nume>`, deci nu mai exista atribuiri globale ascunse.

Ordinea initializarii conteaza: disponibilitatea torch/psutil -> rezolvarea
device-ului -> crearea obiectului de embeddings -> cache-urile.
"""
import os
import threading

from langchain_huggingface import HuggingFaceEmbeddings

from pdfqa.config.models import MODEL_NAME

# ----------------------------------------------------------------------
# Disponibilitatea dependintelor optionale
# ----------------------------------------------------------------------

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False


# ----------------------------------------------------------------------
# Rezolvarea device-ului pentru embeddings
# ----------------------------------------------------------------------

def _resolve_embeddings_device():
    if not TORCH_AVAILABLE:
        return "cpu"
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def _resolve_embeddings_batch_size(device):
    if device == "cuda" and TORCH_AVAILABLE:
        try:
            total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_mem_gb >= 16:
                return 256
            if total_mem_gb >= 8:
                return 128
            if total_mem_gb >= 4:
                return 64
            return 32
        except Exception:
            return 32
    # CPU path
    if PSUTIL_AVAILABLE:
        try:
            total_ram_gb = psutil.virtual_memory().total / (1024**3)
            if total_ram_gb >= 32:
                return 128
            if total_ram_gb >= 16:
                return 64
            if total_ram_gb >= 8:
                return 32
            return 16
        except Exception:
            return 16
    return 16


EMBEDDINGS_DEVICE = _resolve_embeddings_device()

EMBEDDINGS_BATCH_SIZE = _resolve_embeddings_batch_size(EMBEDDINGS_DEVICE)


MAX_WORKERS_CHAPTERS = max(2, os.cpu_count() - 2)


# ----------------------------------------------------------------------
# Obiecte de lunga durata
# ----------------------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={"device": EMBEDDINGS_DEVICE},
    encode_kwargs={"batch_size": EMBEDDINGS_BATCH_SIZE},
)
vectorstore = None
llm = None
current_qa_book = None      # Pentru QA
current_summary_book = None # Pentru Rezumate

# ----------------------------------------------------------------------
# Flag-uri si contorizatoare
# ----------------------------------------------------------------------

stop_processing_flag = False

stop_event = threading.Event()

last_saved_checkpoint = -1

CHECKPOINT_INTERVAL = 5

current_progress_chapters = []

current_filename = ""

current_options = {}

current_level = 1

add_chapter_numbering = True

previous_estimates = []  # [(estimat, real), ...]

timing_summary_stats = {"summary": [], "criticism": []}

extracted_chapters_cache = {}  # {filename: [chapter_titles]}

extracted_chapters_full_cache = {}  # {filename: {"size": int, "mtime": float, "chapters": [..]}}

selected_chapters_for_processing = set()

all_chapters_for_current_file = []

selected_chapters_cache = {}  # {filename: set(selected_chapter_titles)}

bookmarks_tree_cache = {}  # {filename: tree_info}

tree_ui_interaction_cache = {}  # {filename: {"selected": [ids], "expanded": [ids], "initialized": bool}}

runtime_prompt_overrides = {
    "chapter_prompt": "",
    "general_prompt": "",
    "criticism_prompt": "",
    "author_style_prompt": ""
}

runtime_author_style_enabled = False

runtime_language = "ro"


# ----------------------------------------------------------------------
# Presetele active (recalculat dupa import, in prompts/templates.py)
# ----------------------------------------------------------------------

CUSTOM_PROMPT_PRESETS = {}
BUILTIN_PROMPT_PRESETS = {}
DEFAULT_PRESET_NAME = ""
DEFAULT_PRESET = {}