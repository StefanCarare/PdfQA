"""Modele, timpi de expunere si cai ale unor dependente de sistem.

Fiecare valoare poate fi suprascrisa prin variabila de mediu cu acelasi nume.
"""
import os

import pytesseract

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Model pentru rezumate. qwen2.5:7b batut in benchmark pe capitolele reale:
# raspunde consistent in romana, pe cand mistral:latest iese din romaneste la
# unele capitole, iar qwen2.5:3b copia titlurile sectiunilor in loc sa rezumeze.
# Se poate suprapune fara sa modifici codul:  set LLM_MODEL=qwen2.5:3b
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

# Pentru critica anti-halucinatii ramane modelul mic: sarcina e verificabila
# (compara rezumatul cu textul), iar viteza conteaza pe capitol.
CRITICISM_MODEL = os.getenv("CRITICISM_MODEL", "qwen2.5:3b")

# Modelele Ollama disponibile local. Mutate aici (nu in app.py) pentru ca
# interfata sa nu importe aplicatia - s-ar crea ciclu de importuri.
_AVAILABLE_MODELS = None


def list_available_models():
    """Modelele Ollama instalate local. Nu arunca: revine la implicite."""
    global _AVAILABLE_MODELS
    if _AVAILABLE_MODELS is not None:
        return _AVAILABLE_MODELS
    try:
        import subprocess
        r = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
        modele = []
        for ln in (r.stdout or "").splitlines()[1:]:
            nume = ln.split()[0] if ln.split() else ""
            if nume and nume != "NAME":
                modele.append(nume)
        if modele:
            _AVAILABLE_MODELS = sorted(set(modele))
            return _AVAILABLE_MODELS
    except Exception:
        pass
    _AVAILABLE_MODELS = sorted(set([LLM_MODEL, CRITICISM_MODEL]))
    return _AVAILABLE_MODELS


def validate_model_name(nume, implicit):
    """Accepta doar un model disponibil local; altfel revine la implicit."""
    nume = (nume or "").strip()
    if nume in list_available_models():
        return nume
    return implicit

CRITICISM_MAX_SECONDS = int(os.getenv("CRITICISM_MAX_SECONDS", "60"))

CRITICISM_TIMEOUT_MULTIPLIER = float(os.getenv("CRITICISM_TIMEOUT_MULTIPLIER", "5.0"))

USE_OLLAMA_GPU = os.getenv("USE_OLLAMA_GPU", "1") == "1"

CRITICISM_USE_PROCESS = os.getenv("CRITICISM_MULTIPROC", "0") == "1"

CHUNK_SIZE_MEMORY = 100  # Pagini per chunk

SUMMARY_LEVELS = {
    1: "⚡ Rapid (minim)",
    2: "⏩ Basic", 
    3: "⏺️ Standard",
    4: "⏸️ Detaliat",
    5: "⏺️ Complet"
}

TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

POPPLER_PATH = os.getenv("POPPLER_PATH", r"C:\poppler-25.12.0\Library\bin")

# OLLAMA_NUM_GPU era atribuit intr-un try/except in monolit; pastrat identic.
try:
    OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "1"))
except ValueError:
    OLLAMA_NUM_GPU = 1

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# pdf2image cauta poppler in PATH; il adaugam daca nu este deja acolo
if POPPLER_PATH and POPPLER_PATH.lower() not in os.environ.get("PATH", "").lower():
    os.environ["PATH"] = POPPLER_PATH + os.pathsep + os.environ.get("PATH", "")

