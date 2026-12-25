"""Sabloanele de prompt si presetele de stil.

Aici traiesc textele implicite, logica de formatare si incarcarea/salvarea
presetelor in fisierele din prompts/. Presetele active sunt in `state`, pentru
ca UI-ul si pipeline-ul sa vază aceeasi stare.

`_safe_format` foloseste un dict tolerant: un preset scris de utilizator fara
{original_text} nu arunca KeyError, ci lasa placeholderul neatins.
"""
import json

from pdfqa import state
from pdfqa.config.paths import PROMPTS_DIR
from pdfqa.core.logging_utils import logger


DEFAULT_PROMPTS = {
    "chapter_prompt": (
        "Te rog să faci un rezumat {style_hint} al acestui capitol.\n"
        "Exprima-te cursiv. Nu folosi puncte sau liniute de paragraf nou.\n"
        "Răspunde în limba română.\n\n"
        "INSTRUCȚIUNI:\n"
        "- Maximum {word_limit} cuvinte\n"
        "- Include punctele principale\n"
        "- Menționează ideile cheie\n"
        "- NU include titlul capitolului în rezumat\n"
        "- NU repeta fraza 'Titlul capitolului este:'\n"
        "- NU repeta fraza 'Titlul capitolului:'\n"
        "- NU repeta fraza 'Titlul:'\n"
        "- {style_hint_upper}\n"
        "{author_style_hint}\n\n"
        "CONȚINUT: {content}\n\n"
        "REZUMAT ({word_limit} cuvinte):"
    ),
    "general_prompt": (
        "Pe baza rezumatelor capitolelor furnizate, redactează un rezumat general detaliat al cărții, într-un stil narativ, fluent și coerent.\n"
        "\n"
        "OBIECTIV PRINCIPAL:\n"
        "Construiește o prezentare unitară a conținutului cărții, surprinzând ideile fundamentale, argumentele autorului, evoluția temelor și concluziile sale. Rezumatul trebuie să reflecte substanța cărții, nu doar să enumere subiectele abordate.\n"
        "\n"
        "FIDELITATEA FAȚĂ DE SURSĂ:\n"
        "\n"
        "* Folosește exclusiv informațiile prezente în rezumatele capitolelor.\n"
        "* Nu introduce informații externe, presupuneri sau interpretări personale.\n"
        "* Nu modifica sensul afirmațiilor autorului.\n"
        "* Nu transforma ipotezele, opiniile sau explicațiile posibile în certitudini.\n"
        "* Nu completa informațiile incomplete prin deducții speculative.\n"
        "* Dacă o informație este ambiguă, păstrează doar partea care poate fi înțeleasă cu certitudine.\n"
        "* Nu combina informații distincte într-o afirmație nouă, dacă sursa nu stabilește explicit o legătură între ele.\n"
        "\n"
        "CONȚINUTUL REZUMATULUI:\n"
        "\n"
        "* Prezintă contextul general și tema centrală.\n"
        "* Explică ideile principale dezvoltate de autor.\n"
        "* Păstrează argumentele și explicațiile importante.\n"
        "* Include exemplele relevante care ajută la înțelegerea ideilor.\n"
        "* Evidențiază legăturile tematice și logice dintre capitole.\n"
        "* Prezintă evoluția argumentației autorului.\n"
        "* Sintetizează concluziile majore și mesajul general al cărții.\n"
        "\n"
        "REGULI DE SINTEZĂ:\n"
        "\n"
        "* Unește informațiile care tratează aceeași temă, fără să pierzi detaliile importante.\n"
        "* Elimină repetițiile reale, nu ideile distincte care doar au legătură între ele.\n"
        "* Nu repeta aceeași informație în mai multe paragrafe.\n"
        "* Nu transforma rezumatul într-o enumerare de titluri sau teme.\n"
        "* Nu comprima excesiv explicațiile și argumentele.\n"
        "* Nu sacrifica informația importantă pentru reducerea lungimii textului.\n"
        "* Acordă fiecărei teme importante spațiul necesar pentru a-i explica sensul.\n"
        "* Păstrează proporțiile dintre temele principale și cele secundare, conform importanței lor în materialul furnizat.\n"
        "\n"
        "COERENȚĂ ȘI REDACTARE:\n"
        "\n"
        "* Redactează în paragrafe narative, legate logic între ele.\n"
        "* Folosește tranziții naturale între teme.\n"
        "* Fiecare paragraf trebuie să dezvolte o idee sau un grup de idei înrudite.\n"
        "* Explică relațiile dintre idei numai atunci când acestea sunt susținute de sursă.\n"
        "* Evită propozițiile foarte lungi, ambigue sau încărcate cu prea multe informații.\n"
        "* Folosește un limbaj natural, precis și corect gramatical.\n"
        "* Evită formulările artificiale, repetițiile de expresii și generalizările fără conținut.\n"
        "\n"
        "VERIFICARE FINALĂ:\n"
        "Înainte de redactarea răspunsului final, verifică:\n"
        "\n"
        "1. Dacă fiecare afirmație este susținută de rezumatele capitolelor.\n"
        "2. Dacă ideile și argumentele importante au fost păstrate.\n"
        "3. Dacă nu ai combinat informații distincte într-un mod care le schimbă sensul.\n"
        "4. Dacă există repetiții inutile.\n"
        "5. Dacă textul are continuitate logică și narativă.\n"
        "6. Dacă propozițiile sunt complete, clare și corecte gramatical.\n"
        "7. Dacă nu au apărut cuvinte sau expresii din alte limbi fără justificare.\n"
        "\n"
        "Dacă identifici contradicții sau informații neclare în materialul-sursă, nu încerca să le rezolvi prin presupuneri. Menționează-le separat, într-o secțiune intitulată „Observații privind inconsistențele”.\n"
        "\n"
        "RESTRICȚII:\n"
        "\n"
        "* Nu menționa titlul cărții.\n"
        "* Nu inventa autori, titluri, evenimente sau informații.\n"
        "* Nu adăuga introduceri despre procesul de redactare.\n"
        "* Nu include aprecieri personale despre carte sau autor.\n"
        "* Nu utiliza liste sau puncte pentru corpul rezumatului.\n"
        "\n"
        "{author_style_hint}\n"
        "\n"
        "REZUMATELE CAPITOLELOR:\n"
        "{summaries_text}\n"
        "\n"
        "REZUMAT GENERAL:\n"
    ),
    "criticism_prompt": (
        "Analizează acest rezumat și corectează orice inexactitudine sau halucinație.\n"
        "Corectează toate erorile gramaticale și ortografice ale limbii române.\n"
        "IMPORTANT: MENȚINE stilul narativ, NU transforma în liste de puncte!\n\n"
        "INSTRUCȚIUNI:\n"
        "- Compară rezumatul cu originalul\n"
        "- Corectează doar faptele greșite\n"
        "- MENȚINE stilul narativ continuu (fără liste cu \"-\")\n"
        "- Corectează verbele la persoana și timpul potrivit\n"
        "- Folosește forma corectă a substantivelor și adjectivele\n"
        "- Menține stilul fluent și profesional\n"
        "- NU include titlul capitolului în rezumat\n"
        "- NU repeta fraza 'Titlul capitolului este:'\n\n"
        "TITLU CAPITOL: {chapter_title}\n\n"
        "ORIGINAL:\n"
        "{original_text}\n\n"
        "REZUMAT DE VERIFICAT:\n"
        "{summary}\n\n"
        "REZUMAT CORECTAT ȘI FLUID (menține stil narativ continuu):"
    ),
    "author_style_prompt": (
        "Scrie într-un stil apropiat de cel al autorului, păstrând vocabularul, ritmul și tonul textului."
    )
}

PROMPT_PRESETS_HARDCODED = {
    "Personalizat (editabil)": None,
    "Stil academic": {
        "chapter_prompt": (
            "Redă ideile capitolului într-un stil academic, cursiv și coerent, ca într-o prelegere.\n"
            "Menține logica autorului și succesiunea argumentelor.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Maximum {word_limit} cuvinte\n"
            "- Nu folosi liste\n"
            "- Nu include titlul capitolului\n"
            "- {style_hint_upper}\n"
            "{author_style_hint}\n\n"
            "CONȚINUT: {content}\n\n"
            "REZUMAT:"
        ),
        "general_prompt": (
            "Scrie un rezumat general cu tonalitate academică, ca o prelegere sintetică.\n"
            "Leagă ideile și arată cum se construiește argumentul global al cărții.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Nu inventa nimic\n"
            "- Nu menționa numele cărții\n"
            "- Folosește doar rezumatele capitolelor\n"
            "{author_style_hint}\n\n"
            "REZUMATE:\n"
            "{summaries_text}\n\n"
            "REZUMAT GENERAL:"
        ),
        "criticism_prompt": (
            "Corectează doar inexactitățile, păstrând stilul academic și cursiv.\n"
            "Nu transforma în listă. Nu adăuga informații noi.\n\n"
            "ORIGINAL:\n"
            "{original_text}\n\n"
            "REZUMAT:\n"
            "{summary}\n\n"
            "REZUMAT CORECTAT:"
        )
    },
    "Conferință clară": {
        "chapter_prompt": (
            "Imaginează-ți că autorul explică acest capitol într-o conferință: clar, cursiv, fără liste.\n"
            "Folosește un ton natural, fluent, ca o reformulare orală a ideilor principale.\n"
            "Răspunde în limba română.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Maximum {word_limit} cuvinte\n"
            "- Păstrează firul logic al autorului\n"
            "- NU folosi puncte sau liste\n"
            "- NU include titlul capitolului\n"
            "- {style_hint_upper}\n"
            "{author_style_hint}\n\n"
            "TEXT: {content}\n\n"
            "REZUMAT:"
        ),
        "general_prompt": (
            "Scrie rezumatul general ca o mini‑conferință a autorului despre carte.\n"
            "Vrem o prezentare cursivă, cu legături între idei, fără liste, fără titluri.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Folosește doar informațiile din rezumatele capitolelor\n"
            "- Nu inventa nimic\n"
            "- Nu menționa numele cărții\n"
            "{author_style_hint}\n\n"
            "REZUMATELE CAPITOLELOR:\n"
            "{summaries_text}\n\n"
            "REZUMAT GENERAL:"
        ),
        "criticism_prompt": (
            "Verifică rezumatul și corectează inexactitățile.\n"
            "Păstrează stilul narativ cursiv, ca o conferință.\n"
            "Nu transforma în listă.\n\n"
            "ORIGINAL:\n"
            "{original_text}\n\n"
            "REZUMAT:\n"
            "{summary}\n\n"
            "REZUMAT CORECTAT:"
        )
    },
    "Popularizare (TED‑talk)": {
        "chapter_prompt": (
            "Reformulează capitolul ca o mini‑prezentare de popularizare științifică.\n"
            "Vrem un ton clar, accesibil, cursiv, ca într-un TED‑talk al autorului.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Maximum {word_limit} cuvinte\n"
            "- Explică ideile pe înțelesul unui public larg\n"
            "- Nu folosi liste sau puncte\n"
            "- Nu include titlul capitolului\n"
            "- {style_hint_upper}\n"
            "{author_style_hint}\n\n"
            "TEXT: {content}\n\n"
            "REZUMAT:"
        ),
        "general_prompt": (
            "Scrie rezumatul general al cărții ca o prezentare de popularizare științifică.\n"
            "Trebuie să fie cursiv, clar, accesibil și să lege ideile între ele.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Nu inventa nimic\n"
            "- Nu menționa numele cărții\n"
            "- Folosește doar informațiile din rezumatele capitolelor\n"
            "{author_style_hint}\n\n"
            "REZUMATE:\n"
            "{summaries_text}\n\n"
            "REZUMAT GENERAL:"
        ),
        "criticism_prompt": (
            "Corectează inexactitățile din rezumat, păstrând stilul accesibil și narativ.\n"
            "Nu transforma în listă și nu adăuga informații noi.\n\n"
            "ORIGINAL:\n"
            "{original_text}\n\n"
            "REZUMAT:\n"
            "{summary}\n\n"
            "REZUMAT CORECTAT:"
        )
    },
    "Popularizare + analogii": {
        "chapter_prompt": (
            "Reformulează capitolul ca o prezentare de popularizare științifică și folosește analogii simple.\n"
            "Ton clar, accesibil, cursiv, ca un TED‑talk, fără liste.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Maximum {word_limit} cuvinte\n"
            "- Explică pe înțelesul publicului larg\n"
            "- Include 1–2 analogii simple dacă ajută claritatea\n"
            "- Nu folosi liste sau puncte\n"
            "- Nu include titlul capitolului\n"
            "- {style_hint_upper}\n"
            "{author_style_hint}\n\n"
            "TEXT: {content}\n\n"
            "REZUMAT:"
        ),
        "general_prompt": (
            "Scrie rezumatul general ca o prezentare de popularizare științifică și folosește analogii simple.\n"
            "Text cursiv, clar, accesibil, fără liste.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Nu inventa nimic\n"
            "- Nu menționa numele cărții\n"
            "- Folosește doar rezumatele capitolelor\n"
            "- Include analogii când ajută claritatea\n"
            "{author_style_hint}\n\n"
            "REZUMATE:\n"
            "{summaries_text}\n\n"
            "REZUMAT GENERAL:"
        ),
        "criticism_prompt": (
            "Corectează inexactitățile, păstrând stilul accesibil și analogiile.\n"
            "Nu transforma în listă și nu adăuga informații noi.\n\n"
            "ORIGINAL:\n"
            "{original_text}\n\n"
            "REZUMAT:\n"
            "{summary}\n\n"
            "REZUMAT CORECTAT:"
        )
    },
    "Gimnaziu (clasa a‑V‑a)": {
        "chapter_prompt": (
            "Explică ideile capitolului ca pentru un elev de clasa a‑V‑a.\n"
            "Folosește cuvinte simple, propoziții scurte și un ton prietenos.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Maximum {word_limit} cuvinte\n"
            "- Limbaj simplu și clar\n"
            "- Nu folosi liste\n"
            "- Nu include titlul capitolului\n"
            "- {style_hint_upper}\n"
            "{author_style_hint}\n\n"
            "TEXT: {content}\n\n"
            "REZUMAT:"
        ),
        "general_prompt": (
            "Scrie rezumatul general ca pentru un elev de clasa a‑V‑a.\n"
            "Text simplu, clar, fără termeni complicați, fără liste.\n\n"
            "INSTRUCȚIUNI:\n"
            "- Nu inventa nimic\n"
            "- Nu menționa numele cărții\n"
            "- Folosește doar rezumatele capitolelor\n"
            "{author_style_hint}\n\n"
            "REZUMATE:\n"
            "{summaries_text}\n\n"
            "REZUMAT GENERAL:"
        ),
        "criticism_prompt": (
            "Corectează greșelile, păstrând limbajul simplu pentru clasa a‑V‑a.\n"
            "Nu folosi liste și nu adăuga informații noi.\n\n"
            "ORIGINAL:\n"
            "{original_text}\n\n"
            "REZUMAT:\n"
            "{summary}\n\n"
            "REZUMAT CORECTAT:"
        )
    }
}

PRESETS_BUILTIN_FILE = PROMPTS_DIR / "presets_builtin.yaml"

CUSTOM_PRESETS_FILE = PROMPTS_DIR / "presets_custom.json"


# ----------------------------------------------------------------------
# set_runtime_prompts
# ----------------------------------------------------------------------

def set_runtime_prompts(chapter_prompt_text, general_prompt_text, criticism_prompt_text, author_style_enabled, author_style_prompt_text, language_code="ro"):
    state.runtime_prompt_overrides = {
        "chapter_prompt": chapter_prompt_text or "",
        "general_prompt": general_prompt_text or "",
        "criticism_prompt": criticism_prompt_text or "",
        "author_style_prompt": author_style_prompt_text or ""
    }
    state.runtime_author_style_enabled = bool(author_style_enabled)
    state.runtime_language = language_code or "ro"


# ----------------------------------------------------------------------
# get_prompt_template
# ----------------------------------------------------------------------

def get_prompt_template(key):
    override = state.runtime_prompt_overrides.get(key, "")
    if isinstance(override, str) and override.strip():
        return override
    if key == "author_style_prompt":
        return DEFAULT_PROMPTS.get(key, "")
    return DEFAULT_PROMPTS.get(key, "")


# ----------------------------------------------------------------------
# _format_author_style_hint
# ----------------------------------------------------------------------

def _format_author_style_hint():
    if not state.runtime_author_style_enabled:
        return ""
    style_text = state.runtime_prompt_overrides.get("author_style_prompt", "") or DEFAULT_PROMPTS.get("author_style_prompt", "")
    style_text = style_text.strip()
    if not style_text:
        return ""
    return f"STIL AUTOR (opțional): {style_text}"


# ----------------------------------------------------------------------
# _format_language_instruction
# ----------------------------------------------------------------------

def _format_language_instruction():
    if state.runtime_language == "en":
        return "Respond only in English. DO NOT USE other languages."
    return "Răspunde doar în limba română. NU folosi cuvinte din alte limbi."


# ----------------------------------------------------------------------
# _safe_format
# ----------------------------------------------------------------------

def _safe_format(template, **kwargs):
    class _SafeDict(dict):
        def __missing__(self, key):
            return "{" + key + "}"
    return template.format_map(_SafeDict(**kwargs))


# ----------------------------------------------------------------------
# _ensure_language_instruction
# ----------------------------------------------------------------------

def _ensure_language_instruction(prompt, language_instruction):
    if not language_instruction:
        return prompt
    if language_instruction in prompt:
        return prompt
    # Prepend instruction to be extra clear
    return f"{language_instruction}\n\n{prompt}"


# ----------------------------------------------------------------------
# _parse_presets_builtin_yaml
# ----------------------------------------------------------------------

def _parse_presets_builtin_yaml(path):
    """
    Parser simplu pentru presets_builtin.yaml:
    PresetName:
      chapter_prompt: |
        ...
      general_prompt: |
        ...
      criticism_prompt: |
        ...
    """
    try:
        if not path.exists():
            return {}
        lines = path.read_text(encoding="utf-8").splitlines()
        presets = {}
        current_preset = None
        current_key = None
        current_block = []
        def _flush_block():
            nonlocal current_key, current_block
            if current_preset and current_key is not None:
                text = "\n".join(current_block).rstrip("\n")
                presets[current_preset][current_key] = text
            current_key = None
            current_block = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                i += 1
                continue
            indent = len(line) - len(line.lstrip(" \t"))
            # Nivel preset
            if indent == 0 and stripped.endswith(":"):
                _flush_block()
                current_preset = stripped[:-1].strip()
                presets[current_preset] = {}
                i += 1
                continue
            # Nivel chei
            if indent >= 2 and ":" in stripped and stripped.endswith(": |"):
                _flush_block()
                current_key = stripped.split(":", 1)[0].strip()
                i += 1
                continue
            # Linii de bloc
            if current_key is not None and indent >= 4:
                current_block.append(line[4:] if line.startswith("    ") else line.lstrip("\t"))
                i += 1
                continue
            i += 1
        _flush_block()
        return presets
    except Exception as e:
        logger.warning(f"Nu am putut încărca {path}: {e}")
        return {}


# ----------------------------------------------------------------------
# _save_presets_builtin_yaml
# ----------------------------------------------------------------------

def _save_presets_builtin_yaml(path, presets):
    try:
        lines = []
        for preset_name, cfg in presets.items():
            lines.append(f"{preset_name}:")
            for key in ["chapter_prompt", "general_prompt", "criticism_prompt"]:
                value = (cfg.get(key) or "").rstrip()
                lines.append(f"  {key}: |")
                for ln in value.splitlines():
                    lines.append(f"    {ln}")
                lines.append("")
        content = "\n".join(lines).rstrip() + "\n"
        path.write_text(content, encoding="utf-8")
        return True
    except Exception as e:
        logger.warning(f"Nu am putut salva {path}: {e}")
        return False


# ----------------------------------------------------------------------
# load_custom_presets
# ----------------------------------------------------------------------

def load_custom_presets():
    try:
        if CUSTOM_PRESETS_FILE.exists():
            with open(CUSTOM_PRESETS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception as e:
        logger.warning(f"Nu am putut încărca preseturi custom: {e}")
    return {}


# ----------------------------------------------------------------------
# save_custom_presets
# ----------------------------------------------------------------------

def save_custom_presets(data):
    try:
        with open(CUSTOM_PRESETS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.warning(f"Nu am putut salva preseturi custom: {e}")
        return False


# ----------------------------------------------------------------------
# get_all_preset_names
# ----------------------------------------------------------------------

def get_all_preset_names():
    return list(state.BUILTIN_PROMPT_PRESETS.keys()) + list(state.CUSTOM_PROMPT_PRESETS.keys())


# ----------------------------------------------------------------------
# _ensure_format_instruction
# ----------------------------------------------------------------------

_FORMAT_INSTRUCTION = (
    "\n\nFORMAT - respectă-l exact:\n"
    "- Scrie DIRECT rezumatul, fără nicio introducere. Nu scrie \"Rezumat:\", "
    "\"Iată rezumatul\", \"Acesta este un rezumat\" și niciun alt preambul.\n"
    "- Scrie în paragrafe de proză continuă. Fără titluri, fără markdown "
    "(**), fără liste cu bullet-uri, fără numerotare.\n"
    "- Nu repetă titlul capitolului.\n"
    "- Nu inventa: folosește doar fapte, persoane, cifre și întâmplări care "
    "apar în textul dat. Dacă informația nu e în text, nu o completa.\n"
    "- Ortografie românească corectă, cu toate diacriticele: ă â î ș ț."
)


def _ensure_format_instruction(prompt):
    """Adaugă instrucțiunea de format la sfârșitul promptului.

    Toate cele 30 de șabloane se termină cu "REZUMAT:" - modelul vede
    ancora și îi răspunde "Rezumatul textului este următorul:". Nu
    modificăm fiecare șablon în parte: instrucțiunea se adaugă o singură
    dată, aici, ca în _ensure_language_instruction.
    """
    if not prompt or "FORMAT - respectă-l exact" in prompt:
        return prompt
    return prompt + _FORMAT_INSTRUCTION