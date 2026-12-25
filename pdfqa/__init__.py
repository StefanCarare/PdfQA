"""PDF QA Assistant - nucleul aplicatiei.

ROOT este singurul loc unde se deduce radacina proiectului, ca modulele
interioare sa nu fie nevoite sa numere niveluri pana la ei insisi.
"""
from pathlib import Path

# Rădăcina proiectului = folderul care conine acest pachet (adică `pdfqa/`).
ROOT = Path(__file__).resolve().parent
