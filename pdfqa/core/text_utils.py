"""Utilitare de text: formate de timp, estimari de procesare, normalizare de titluri.

Functii fara efecte secundare, usor de testat izolat.
"""
import re
import unicodedata

from pdfqa import state
from pdfqa.config.models import SUMMARY_LEVELS
from pdfqa.core.logging_utils import logger

# ----------------------------------------------------------------------
# format_time
# ----------------------------------------------------------------------

def format_time(seconds):
    """Formatează secunde în format prietenos - rotunjire inteligentă."""
    if seconds < 0:
        return "0s"
    
    # Pentru timpi foarte scurți, păstrăm zecimalele
    if seconds < 1:
        return f"{seconds:.2f}s"
    
    # Pentru timpi de 1 secundă sau mai mulți, rotunjim la întreg
    total_seconds = round(seconds)
    
    if total_seconds < 60:
        return f"{total_seconds}s"
    elif total_seconds < 3600:
        minutes = total_seconds // 60
        secs = total_seconds % 60
        if secs == 0:
            return f"{minutes}m"
        else:
            return f"{minutes}m {secs}s"
    else:
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        if secs == 0 and minutes == 0:
            return f"{hours}h"
        elif secs == 0:
            return f"{hours}h {minutes}m"
        else:
            return f"{hours}h {minutes}m {secs}s"


# ----------------------------------------------------------------------
# estimate_chapter_time
# ----------------------------------------------------------------------

def estimate_chapter_time(text_length, level=None):
    """
    Estimează timpul de procesare pentru un capitol bazat pe lungimea textului.
    
    Formula bazată pe observații reale:
    - 1000 caractere → ~5 secunde
    - 5000 caractere → ~15 secunde  
    - 10000 caractere → ~25 secunde
    """
    # Ajustare pentru nivel (tăierea conținutului în summarize_chapter_adaptive)
    if level is not None:
        level_max_chars = {1: 1500, 2: 2500, 3: 4000, 4: 6000, 5: 8000}
        max_chars = level_max_chars.get(level, None)
        if max_chars is not None:
            text_length = min(text_length, max_chars)

    # Parametri determinați empiric:
    base_speed = 200  # caractere/secundă (viteza medie de procesare)
    base_time = 2     # secunde overhead minim
    
    # Calcul estimare:
    estimated_time = (text_length / base_speed) + base_time
    
    # Limitări rezonabile:
    min_time = 3   # minim 3 secunde
    max_time = 60  # maxim 60 secunde (1 minut)
    
    return max(min_time, min(estimated_time, max_time))


# ----------------------------------------------------------------------
# estimate_book_summary_time_ml
# ----------------------------------------------------------------------

def estimate_book_summary_time_ml(num_chapters, avg_chapter_length):
    """Estimare ML simplă."""
    total_characters = avg_chapter_length * num_chapters
    slope = 0.004
    intercept = 90
    chapter_multiplier = 15
    estimated_time = (total_characters * slope) + intercept + (num_chapters * chapter_multiplier)
    correction_factor = 1.8
    return max(45, int(estimated_time * correction_factor))


# ----------------------------------------------------------------------
# estimate_book_summary_time_learn
# ----------------------------------------------------------------------

def estimate_book_summary_time_learn(num_chapters, avg_chapter_length):
    """Estimare care învață din erorile anterioare."""
    
    # Calcul estimare inițială cu formula ML
    estimated = estimate_book_summary_time_ml(num_chapters, avg_chapter_length)
    
    # Dacă avem date anterioare, ajustăm:
    if state.previous_estimates:
        # Calculăm media raportului real/estimat
        ratios = [real/max(est, 1) for est, real in state.previous_estimates]
        avg_ratio = sum(ratios) / len(ratios)
        estimated = int(estimated * avg_ratio)
        logger.info(f"Adjustare estimare bazată pe {len(state.previous_estimates)} cazuri anterioare: factor {avg_ratio:.2f}")
    
    # Clamp durate exagerate la o limita rezonabila (bazata pe volumul total)
    total_characters = avg_chapter_length * num_chapters
    estimated_max = max(120, int(total_characters / 2000) + 60)  # ~2k caractere/sec + buffer
    estimated = min(estimated, estimated_max)
    return max(30, estimated)  # Minim 30 secunde


# ----------------------------------------------------------------------
# normalize_title_for_matching
# ----------------------------------------------------------------------

def normalize_title_for_matching(title):
    """Normalizează titlul pentru matching mai bun."""
    if not title:
        return ""
    
    # Elimină spații multiple
    title = re.sub(r'\s+', ' ', title.strip())
    
    # Elimină caractere speciale comune care pot varia
    title = re.sub(r'[^\w\s\u00C0-\u017F\-:]', '', title)  # Permite litere cu diacritice, cifre, spații, -, :
    
    return title.strip().lower()


# ----------------------------------------------------------------------
# make_unique_titles
# ----------------------------------------------------------------------

def make_unique_titles(titles):
    """Transformă titlurile duplicate în variante unice cu sufix (2), (3), ..."""
    counts = {}
    unique = []
    for title in titles:
        base = title or ""
        counts[base] = counts.get(base, 0) + 1
        if counts[base] == 1:
            unique.append(base)
        else:
            unique.append(f"{base} ({counts[base]})")
    return unique


# ----------------------------------------------------------------------
# make_unique_chapter_labels
# ----------------------------------------------------------------------

def make_unique_chapter_labels(chapters):
    titles = [ch.get('title', '') for ch in chapters]
    return make_unique_titles(titles)


# ----------------------------------------------------------------------
# get_level_from_ui
# ----------------------------------------------------------------------

def get_level_from_ui(ui_level):
    level_mapping = {v: k for k, v in SUMMARY_LEVELS.items()}
    return level_mapping.get(ui_level, 1)


# ----------------------------------------------------------------------
# record_actual_time
# ----------------------------------------------------------------------

def record_actual_time(estimated_time, actual_time):
    """Înregistrează timpul real pentru învățare."""
    state.previous_estimates.append((estimated_time, actual_time))
    if len(state.previous_estimates) > 10:
        state.previous_estimates.pop(0)
    logger.info(f"Înregistrat: estimat={estimated_time}s, real={actual_time}s, ratio={actual_time/max(estimated_time,1):.2f}")


# ----------------------------------------------------------------------
# clean_summary - formatarea iesirii din LLM
# ----------------------------------------------------------------------

# Modelul isi scrie uneori propriul preambul ("Iata rezumatul...", "Rezumat:").
# Nu e o problema de model, ci de prompt: daca nu i se spune cum arata un
# rezumat, el improvizeaza - si la capitolul 2 scrie altfel decat la 5.
# Curatarea e determinista, nu cerere catre model: aceeași ieșire la fiecare
# capitol, si se poate testa.

# Se verifica pe forma fara diacritice, pentru ca modelul scrie si "Iata",
# si "Iată". Radacina e "rezum", nu "rezumatul": la Liber arbitru modelul a
# scris "Resumul este urmatorul:" - cu litera lipsa, si forma exacta nu se
# potrivea, deci preambulul trecea nedetectat.
_PREAMBULE = (
    "rezum", "summary", "rezumatul", "rezumat", "resum",
    "acesta este", "acesta ar fi", "mai jos", "in cele ce urmeaza",
    "textul rezumatului", "iat",
)


def _fara_diacritice(text):
    out = []
    for ch in unicodedata.normalize("NFKD", text):
        if not unicodedata.combining(ch):
            out.append(ch)
    return "".join(out)


def strip_summary_preamble(text):
    """Scoate liniile de meta-informatie de la inceputul rezumatului.

    Regula e deliberat stricta: o linie e meta doar daca se TERMINA cu
    ":" (introduce rezumatul) sau e o eticheta scurta de forma
    "Rezumat: ...". Altfel o propozitie legitima care incepe cu
    "Rezumatul autorului despre..." ar fi pierduta.
    """
    if not text:
        return ""
    lines = text.split("\n")
    primul_util = 0
    for linie in lines[:6]:                      # doar la inceput
        s = linie.strip()
        if not s:
            continue
        f = _fara_diacritice(s).lower().lstrip(" .:,-*#")
        e_meta = any(f.startswith(p) for p in _PREAMBULE)
        introduce = s.endswith(":")                      # "Iata rezumatul ...:"
        # eticheta scurta: "Rezumat: X" / "Summary: X" - doua puncte la inceput
        primele = f[:16]
        eticheta = ":" in primele and len(f) <= 60
        if e_meta and (introduce or eticheta):
            primul_util += 1
            continue
        break
    return "\n".join(lines[primul_util:]).strip()


def _inline_markup(line):
    """Dezbraca o linie: **bold**, ### titlu, - bullet, 1. numerotare."""
    s = line.strip()
    s = re.sub(r"^#{1,6}\s*", "", s)              # titluri markdown
    s = re.sub(r"^(\d+)[.)]\s+", "", s)           # "1. " / "1) "
    s = re.sub(r"^[-*•]\s+", "", s)              # "- " / "* "
    s = s.replace("**", "").replace("__", "")
    return s.strip()


def flatten_summary_markup(text):
    """Aduce rezumatul la prosa: fara bold, fara liste, fara numerotare."""
    if not text:
        return ""
    blocuri, curent = [], []
    for linie in text.split("\n"):
        s = _inline_markup(linie)
        if not s:
            if curent:
                blocuri.append(" ".join(curent))
                curent = []
            continue
        # un titlu scurt ramane necuplat urmat de continuare -> devine propozitie
        curent.append(s)
    if curent:
        blocuri.append(" ".join(curent))
    rezultat = []
    for b in blocuri:
        b = re.sub(r"\s+([,.;:!?])", r"\1", b)
        b = re.sub(r"\s{2,}", " ", b).strip()
        b = b[0].upper() + b[1:] if b else b
        if b:
            rezultat.append(b)
    return "\n\n".join(rezultat)


def clean_summary(text):
    """Rezumatul, in forma pe care o citim cu toate: curat, in prosa.

    Nu atinge continutul - doar elimina marcajele si meta-informatia.
    Un rezumat deja corect rămâne practic neatins.
    """
    if not text:
        return ""
    curent = strip_summary_preamble(text)
    return flatten_summary_markup(curent)


# ----------------------------------------------------------------------

# Modelul isi scrie uneori propriul preambul ("Iata rezumatul...", "Rezumat:").
# Nu e o problema de model, ci de prompt: daca nu i se spune cum arata un
# rezumat, el improvizeaza - si la capitolul 2 scrie altfel decat la 5.
# Curatarea e determinista, nu cerere catre model: aceeași ieșire la fiecare
# capitol, si se poate testa.

# Se verifica pe forma fara diacritice, pentru ca modelul scrie si "Iata",
# si "Iată". Radacina e "rezum", nu "rezumatul": la Liber arbitru modelul a
# scris "Resumul este urmatorul:" - cu litera lipsa, si forma exacta nu se
# potrivea, deci preambulul trecea nedetectat.
_PREAMBULE = (
    "rezum", "summary", "rezumatul", "rezumat", "resum",
    "acesta este", "acesta ar fi", "mai jos", "in cele ce urmeaza",
    "textul rezumatului", "iat",
)


def _fara_diacritice(text):
    """Normalizeaza pentru comparatie, ignorand diacriticele."""
    dec = unicodedata.normalize("NFKD", text)
    return "".join(c for c in dec if not unicodedata.combining(c))


_CUVINTE_FRECVENTE = set("""
a acea aceasta această aceea acei acel acela acele acelea acest acesta aceste
acestea acestei acestui aceşti acești aceia acei ai aia aibă aici al ale alea altceva
am ar are as asemenea asta astea astăzi asupra atât atâta atâţi atâți au avea avem
aveţi azi aş aşadar ca care caut ce cel ceva chiar ci cinci cine cineva contra
cu cum cumva curând curînd da dacă dar de deci deja deoarece departe deşi deşi
din dintr dintre doar două drept după ea ei el ele eram este eşti eu face fără fi
fie fiecare fii fim fiu frumos graţie grație iar ieri îi îl îmi împotriva în
înainte încât încît între într întrucât întrucît îţi îți la le li lor lui mă mai
mâine mea mei mele mereu meu mi mie mine mult multă mulţi mulți mulţumesc
mulțumesc ne nevoie nicăieri nici niciodată nimeni nimeri nimic nişte niște noastră
noastre noi noroc nostru nouă nu ori oricând oricare oricât orice oricum oriunde
până patru pe pentru peste pic poate pot prea prima primul prin printr puţin
puțin puţina puțina puţină puțină rog sa să săi sale sau se şi şi si sint sintem
spate spre sub sunt suntem sunteţi sută tăi tale tău te ţi ţie ti tine toată
toate tot totuşi totuși toţi toți trei treia treilea tu un una unde undeva unei
uneia unele uneori unii unor unora unu unui unuia unul vă vi voastră voastre voi
vor vostru vouă voştri voștri vreme vreo vreun zece zero zi zice ă î â ș ț
""".split())

def _cuvinte_sursa(text):
    """Cuvintele sursei, dupa de-hifenizare.

    Textul vine din PDF: "ac-\ntiuni", "sugere aza", "re-adare" cu soft
    hyphen. Fara aceasta, orice cuvant scris altfel decat in PDF pare
    inventat.
    """
    t = text.replace("\u00ad", "")
    t = re.sub(r"[-\u2010\u2011]\s*\n\s*", "", t)
    t = re.sub(r"[-\u2010\u2011]\s+", "", t)
    t = re.sub(r"\s+", " ", t)
    return [_fara_diacritice(w) for w in re.findall(r"[^\W\d_]{3,}", t.lower())]


_CUVINTE_LEGATURA = set(
    "sugereaza demonstreaza demonstreaza arata indica indica evident evidenta concluzioneaza "
    "concluzioneaza rezuma rezumat rezultat rezulta subliniaza subliniat sugere "
    "este sunt poate probabil asemenea aceeasi aceasta in consecinta".split()
)


def termeni_nejustificati(rezumat, sursa, min_lungime=6, prefix=5, limita=12):
    """Cuvinte cu continut din rezumat care NU se regasesc in sursa.

    Nu sunt greseli de limba, sunt cuvinte inventate de model: in Liber
    arbitru, rezumatul spune "stat de histerie post-partulara" si
    "o accidentare", iar cartea nu contine nici "histerie", nici
    "post-part", nici "accidentare".

    Comparatia se face pe radacina (primele `prefix` litere) si ignora
    diacriticele, pentru ca o gresela de ortografie sa nu fie raportata
    ca inventie, iar "studiile"/"studii" sa fie acceptate.
    """
    if not rezumat or not sursa:
        return []
    # fara niciun separator: "su-gerea-\nza" devine "sugereaza"
    compact = re.sub(r"[^a-z]", "", _fara_diacritice(sursa.lower()))
    radacini = {_fara_diacritice(c)[:prefix] for c in _cuvinte_sursa(sursa)}
    radacini = {r for r in radacini if len(r) >= min(2, prefix)}
    cunoscute = {_fara_diacritice(c) for c in _CUVINTE_FRECVENTE}
    gasite = []
    for cuv in re.findall(r"[^\W\d_]{%d,}" % min_lungime, rezumat.lower()):
        c = _fara_diacritice(cuv)
        cunoscute.update(_CUVINTE_LEGATURA)
        if c in cunoscute or c[:prefix] in radacini or c in compact:
            continue
        if c not in [g[0] for g in gasite]:
            gasite.append((c, cuv))
        if len(gasite) >= limita:
            break
    return gasite
