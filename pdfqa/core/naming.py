"""Normalizarea si numerotarea titlurilor de capitol.

Incluie detectia materialului de front matter (prefata, cuprins) pentru a
incepe renumerotarea de la prima parte de continut real.
"""
import re
import unicodedata

from pdfqa import state


FRONT_MATTER_TITLES = {
    "prefata", "preface", "foreword", "cuvant inainte", "cuvant-inainte",
    "introducere", "introduction",
    "multumiri", "acknowledgements", "acknowledgments",
    "cuprins", "sumar", "toc", "contents",
    "precarte", "pre-carte", "cover"
}


# ----------------------------------------------------------------------
# sanitize_bookmark_title_for_numbering
# ----------------------------------------------------------------------

def sanitize_bookmark_title_for_numbering(title):
    """
    Curăță prefixele de tip număr + punct când numerotarea capitolelor este activă.
    Evită dublarea de forma "1. 1. Introducere".
    """
    if not title:
        return ""

    cleaned = title.strip()
    if not state.add_chapter_numbering:
        return cleaned

    # Curățăm întâi forme de tip:
    # - "Partea I." / "Partea a II-a."
    # - "Partea intai." / "Partea a doua." / "Partea a treia."
    cleaned = re.sub(
        r'^\s*partea\s+(?:(?:a\s+)?[IVXLCDM]+(?:-a)?|(?:a\s+)?(?:intai|întâi|intaia|întâia|prima|primul|a\s+doua|al\s+doilea|a\s+treia|al\s+treilea|a\s+patra|al\s+patrulea|a\s+cincea|al\s+cincilea|a\s+sasea|a\s+șasea|al\s+saselea|al\s+șaselea|a\s+saptea|a\s+șaptea|al\s+saptelea|al\s+șaptelea|a\s+opta|a\s+noua|a\s+zecea))\s*[\.\)\-:]*\s*',
        '',
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    # Curățăm forme de tip "Capitolul 1." / "Cap. 4)" de la început
    cleaned = re.sub(
        r'^\s*(?:capitolul|cap\.)\s*(?:\d+|[IVXLCDM]+)\s*(?:-a|-lea|-ul)?\s*[\.\)\-:]*\s*',
        '',
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    # Elimină unul sau mai multe prefixe de numerotare la început:
    # - arabe: 1. / 2) / 10-
    # - romane: I. / II) / IV-
    # Exemple: "I. Titlu", "1.2. Titlu", "II. 3. Titlu"
    cleaned = re.sub(
        r'^\s*(?:(?:\d+|[IVXLCDM]+|[A-Z])\s*[\.\)\-]\s*)+',
        '',
        cleaned,
        flags=re.IGNORECASE
    ).strip()
    return cleaned if cleaned else title.strip()


# ----------------------------------------------------------------------
# _normalize_for_front_matter
# ----------------------------------------------------------------------

def _normalize_for_front_matter(title):
    if not title:
        return ""
    text = title.strip().lstrip("\ufeff").lower()
    text = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ----------------------------------------------------------------------
# _starts_with_structural_number
# ----------------------------------------------------------------------

def _starts_with_structural_number(title):
    """Detectează prefixe structurale (numeric/roman) inclusiv forme cu 'Partea ...'."""
    if not title:
        return False
    direct_number = re.match(r'^\s*(?:\d+|[IVXLCDM]+)\s*[\.\)\-]\s+\S', title, flags=re.IGNORECASE)
    partea_roman = re.match(
        r'^\s*partea\s+(?:a\s+)?[IVXLCDM]+(?:-a)?\s*[\.\)\-:]?\s+\S',
        title,
        flags=re.IGNORECASE
    )
    partea_words = re.match(
        r'^\s*partea\s+(?:a\s+)?(?:intai|întâi|intaia|întâia|prima|primul|doua|a\s+doua|al\s+doilea|a\s+treia|al\s+treilea|a\s+patra|al\s+patrulea|a\s+cincea|al\s+cincilea|a\s+sasea|a\s+șasea|al\s+saselea|al\s+șaselea|a\s+saptea|a\s+șaptea|al\s+saptelea|al\s+șaptelea|a\s+opta|a\s+noua|a\s+zecea)\s*[\.\)\-:]?\s+\S',
        title,
        flags=re.IGNORECASE
    )
    capitol_numbered = re.match(
        r'^\s*(?:capitolul|cap\.)\s*\d+\s*[\.\)\-:]?\s+\S',
        title,
        flags=re.IGNORECASE
    )
    return bool(direct_number or partea_roman or partea_words or capitol_numbered)


# ----------------------------------------------------------------------
# _is_front_matter_title
# ----------------------------------------------------------------------

def _is_front_matter_title(title):
    """Heuristică pentru secțiuni de început (Prefață/Introducere/etc.)."""
    if not title:
        return False
    base = re.sub(r'^\s*(?:(?:\d+|[IVXLCDM]+|[A-Z])\s*[\.\)\-]\s*)+', '', title, flags=re.IGNORECASE).strip()
    norm = _normalize_for_front_matter(base)
    if not norm:
        return False
    for candidate in FRONT_MATTER_TITLES:
        if norm == candidate or norm.startswith(candidate + " "):
            return True
    return False


# ----------------------------------------------------------------------
# generate_hierarchical_number
# ----------------------------------------------------------------------

def generate_hierarchical_number(level_stack):
    """Generează numărul ierarhic (ex: 1.1.2) din stack-ul de niveluri."""
    return '.'.join(map(str, level_stack))


# ----------------------------------------------------------------------
# _indent_level
# ----------------------------------------------------------------------

def _indent_level(raw_line):
    """Calculează nivelul de indentare pe baza taburilor și spațiilor."""
    if raw_line is None:
        return 0
    # Numărăm taburile și grupuri de 4 spații
    tabs = 0
    spaces = 0
    for ch in raw_line:
        if ch == '\t':
            tabs += 1
        elif ch == ' ':
            spaces += 1
        else:
            break
    if tabs > 0:
        return tabs
    # Fallback: acceptăm și indentări pe 2 sau 4 spații
    if spaces >= 4 and spaces % 4 == 0:
        return spaces // 4
    if spaces >= 2 and spaces % 2 == 0:
        return spaces // 2
    return 0
