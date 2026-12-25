"""Detectarea limbii si fortarea raspunsului in limba ceruta.

Regula e euristica: se numara marcajele englezesti vs romanesti si se cere
absenta diacriticelor. Fara LLM, pentru ca un apel la model costa secunde.
"""



# ----------------------------------------------------------------------
# _looks_english
# ----------------------------------------------------------------------

def _looks_english(text):
    """Heuristic: detect likely English."""
    if not text:
        return False
    sample = text.lower()
    english_markers = [
        " the ", " and ", " of ", " to ", " in ", " is ", " are ", " that ", " this ", " these ",
        " for ", " with ", " as ", " by ", " from ", " which ", " has ", " have ", " can ", " may "
    ]
    romanian_markers = [
        " și ", " este ", " sunt ", " pentru ", " cu ", " din ", " care ", " acest", " această",
        " aceste", " despre ", " fără ", " doar ", " dintre "
    ]
    eng_hits = sum(1 for m in english_markers if m in sample)
    ro_hits = sum(1 for m in romanian_markers if m in sample)
    has_diacritics = any(ch in sample for ch in "ăâîșț")
    # If many English markers, few Romanian markers, and no diacritics, treat as English
    return eng_hits >= 3 and ro_hits <= 1 and not has_diacritics


# ----------------------------------------------------------------------
# _force_language
# ----------------------------------------------------------------------

def _force_language(text, target_lang, llm_instance=None):
    """If text appears in wrong language, rewrite to target."""
    if target_lang == "ro":
        if not _looks_english(text):
            return text
        if llm_instance is None:
            return text
        fix_prompt = (
            "Răspunde doar în limba română. NU folosi cuvinte din alte limbi.\n"
            "Rescrie textul de mai jos integral în română, păstrând sensul:\n\n"
            f"{text}"
        )
        try:
            rewritten = llm_instance.invoke(fix_prompt)
            return rewritten.strip()
        except Exception:
            return text
    if target_lang == "en":
        # Optional: ensure English only (skip for now)
        return text
    return text
