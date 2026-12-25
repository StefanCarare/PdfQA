"""Catile proiectului - singurul loc unde se decid.

Regulile:
  1. Nicio cale nu se scrie nicăieri altundeva; totul se importă de aici.
  2. Implicit, totul trăiește DENTRU proiectului (pdfqa/data/), ca o copie
     curată a sursei să fie suficientă pentru o rulare proaspătă.
  3. Fiecare cale poate fi mutată prin variabilă de mediu.
  4. Nimic nu depinde de directorul de lucru curent.

Ce se află în data/, pe scurt:
    library/    cartile tale, neprocesate: .pdf + .txt de bookmark-uri  (INTRARE)
    processed/  cartile deja procesate:    .pdf + _summary.json + _edited.json
    exports/    rezumatele exportate din interfata: .pdf / .csv
    index/      indexul vectorial Chroma, pentru intrebari
    history/    istoricul intrebarilor si rezumatelor (.csv)
"""
import os
from pathlib import Path

from pdfqa import ROOT

# --- sursa ---------------------------------------------------------------
# ROOT = parintele pachetului pdfqa, adica radacina proiectului.
BASE_DIR = Path(ROOT)

PROMPTS_DIR = Path(os.environ.get("PDFQA_PROMPTS_DIR") or BASE_DIR / "prompts")

# --- date ale utilizatorului ----------------------------------------------
# Radacina datelor. Implicit: <proiect>/data, ca sursa sa nu se umple cu
# fisiere produse de utilizator.
DATA_DIR = Path(os.environ.get("PDFQA_DATA_DIR") or BASE_DIR / "data")

# Cartile tale, pe care vrei sa le procesezi (intrare).
LIBRARY_DIR = Path(os.environ.get("PDFQA_LIBRARY_DIR") or DATA_DIR / "library")
# Numele vechi pastrat pentru compatibilitate cu restul codului.
DATA_PDFS_DIR = LIBRARY_DIR

# Cartile deja procesate: PDF + rezumatele generate (iesire).
PROCESSED_DIR = Path(os.environ.get("PDFQA_PROCESSED_DIR") or DATA_DIR / "processed")
UPLOAD_FOLDER = str(PROCESSED_DIR)

# Rezumatele exportate din interfata (butonul de export).
EXPORTS_FOLDER = str(Path(os.environ.get("PDFQA_EXPORTS_DIR") or DATA_DIR / "exports"))

# Indexul vectorial Chroma, folosit la intrebari.
VECTORSTORE_PATH = str(Path(os.environ.get("PDFQA_INDEX_DIR") or DATA_DIR / "index"))
VECTORSTORE_CURRENT = VECTORSTORE_PATH

# Istoricul intrebarilor si rezumatelor.
HISTORY_DIR = str(Path(os.environ.get("PDFQA_HISTORY_DIR") or DATA_DIR / "history"))
QA_HISTORY_CSV = str(Path(HISTORY_DIR) / "qa_history.csv")
SUMMARIES_HISTORY_CSV = str(Path(HISTORY_DIR) / "summaries_history.csv")


def ensure_directories():
    """Creeaza directoarele la pornire (o singura data, idempotent)."""
    for p in (PROMPTS_DIR, LIBRARY_DIR, PROCESSED_DIR, Path(EXPORTS_FOLDER),
              Path(VECTORSTORE_PATH), Path(HISTORY_DIR)):
        p.mkdir(parents=True, exist_ok=True)


def describe():
    """Rezumat al cailor - util la diagnosticare."""
    return {
        "BASE_DIR": str(BASE_DIR),
        "PROMPTS_DIR": str(PROMPTS_DIR),
        "DATA_DIR": str(DATA_DIR),
        "LIBRARY_DIR": str(LIBRARY_DIR),
        "PROCESSED_DIR": str(PROCESSED_DIR),
        "EXPORTS_FOLDER": EXPORTS_FOLDER,
        "VECTORSTORE_PATH": VECTORSTORE_PATH,
        "HISTORY_DIR": HISTORY_DIR,
    }

