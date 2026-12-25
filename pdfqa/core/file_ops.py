"""Utilitare pentru fisiere: copiere rezilienta pe Windows.

Pe Windows, un fisier deschis de alt program (browser cu viewer PDF integrat,
editor, Explorer cu panou de previzualizare) blocheaza scrierea, iar
shutil.copy2 arunca un "Errno 22 Invalid argument" greu de inteles. Aici
reparam si explicam.
"""
import os
import shutil
import time
from pathlib import Path

# Proba cu care verificam daca putem scrie in fisier.
_DIALOG = "locatie deschisa de un alt program"


def is_writable(path, timeout=0.4):
    """Verifica daca putem SCRIE efectiv in fisier (nu doar deschide).

    Un PDF deschis intr-un viewer Chromium e deschis cu acces partajat: se poate
    citi, dar nu se poate trunchia/scrie. De aceea proba scrie inapoi exact
    aceeasi valoare, fara a modifica continutul.
    """
    path = Path(path)
    deadline = time.time() + timeout
    while True:
        try:
            with open(path, "r+b") as f:
                if f.seekable() and f.tell() is not None:
                    f.seek(0)
                    b = f.read(1)
                    f.seek(0)
                    f.write(b)      # scriere reala, cu aceeasi valoare
                    f.flush()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if time.time() >= deadline:
                return False
            time.sleep(0.1)


def copy_file_resilient(src, dst, retries=5, wait=1.0):
    """Copieaza src peste dst, retruind daca fisierul e blocat.

    Ridica un RuntimeError cu mesaj lizibil daca blocarea persista - mult mai
    util decat "Errno 22" pentru utilizator.
    """
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        return  # deja in loc

    last = None
    for attempt in range(1, retries + 1):
        try:
            shutil.copy2(src, dst)
            return
        except OSError as e:
            last = e
            if getattr(e, "winerror", None) not in (5, 32, 33) and e.errno not in (13, 22):
                raise  # altceva decat blocarea - nu insistam
            if attempt < retries:
                time.sleep(wait)

    raise RuntimeError(
        f"Nu am putut salva '{dst.name}': {_DIALOG} "
        f"(browser cu viewer PDF, editor, sau panou de previzualizare din "
        f"Explorer). Inchide-l si apas iar Procesare.\n"
        f"Detaliu tehnic: {last}")


def files_identical(a, b):
    """Compara doua fisiere fara a le citi integral in memorie."""
    a, b = Path(a), Path(b)
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca, cb = fa.read(1 << 20), fb.read(1 << 20)
                if ca != cb:
                    return False
                if not ca:
                    return True
    except OSError:
        return False


def copy_if_needed(src, dst, retries=3, wait=0.8):
    """Copieaza src peste dst doar daca e necesar.

    Intoarce (stare, motiv):
      ("nou", "")       - fisierul a fost creat
      ("identic", "")   - exista deja cu continut identic, nu am atins nimic
      ("esuat", motiv)  - blocat; apelul NU trebuie sa aborteze procesarea

    Reprocesarea aceleiasi carti e cazul obisnuit: fisierul exista deja in
    uploads/ si, pe Windows, un PDF deschis in browser il blocheaza. Suprascrisul
    ar fi inutil, deci il evitam.
    """
    src, dst = Path(src), Path(dst)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        try:
            if src.resolve() == dst.resolve() or files_identical(src, dst):
                return "identic", ""
        except OSError:
            pass

    try:
        copy_file_resilient(src, dst, retries=retries, wait=wait)
        return "nou", ""
    except (RuntimeError, OSError) as e:
        # Ultima impresie: poate s-a eliberat intre timp
        try:
            if files_identical(src, dst):
                return "identic", ""
        except OSError:
            pass
        return "esuat", str(e).splitlines()[0]


def open_in_file_manager(folder):
    """Deschide un folder in managerul de fisiere al sistemului.

    Returneaza un mesaj gata de afisat in interfata.
    """
    import platform
    import subprocess

    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if platform.system().lower().startswith("win"):
            subprocess.Popen(["explorer", str(folder.resolve())])
        elif platform.system().lower() == "darwin":
            subprocess.Popen(["open", str(folder.resolve())])
        else:
            subprocess.Popen(["xdg-open", str(folder.resolve())])
        return f"📂 Am deschis folderul: {folder}"
    except Exception as e:
        return f"⚠️ Nu am putut deschide folderul: {e}"


def folder_is_locked(path):
    """Diagnostic: ce fisiere din folder nu pot fi scrise."""
    if not Path(path).is_dir():
        return []
    return [f.name for f in Path(path).iterdir()
            if f.is_file() and not is_writable(f, timeout=0.0) and os.access(f, os.R_OK)]
