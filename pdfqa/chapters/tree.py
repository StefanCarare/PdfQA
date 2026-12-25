"""Arborele de capitole: structura ierarhica si sinteza pe niveluri.

Unele carti au capitole si subcapitole. Arborele pastreaza relatiile parinte-
copil, iar rezumatele se propaga de jos in sus: mai intai frunzele, apoi
parintii, fiecare primind ca intrare rezumatele copiilor.

Functiile cu prefix `_` sunt interne si nu au efecte de latura.
"""
from pathlib import Path

from pdfqa import state
from pdfqa.config.models import LLM_MODEL
from pdfqa.core.logging_utils import live_log, logger
from pdfqa.core.text_utils import normalize_title_for_matching
from pdfqa.llm.summarize import summarize_chapter_adaptive

# ----------------------------------------------------------------------
# _get_tree_info_for_filename
# ----------------------------------------------------------------------

def _get_tree_info_for_filename(filename):
    if not filename:
        return None
    if filename in state.bookmarks_tree_cache:
        return state.bookmarks_tree_cache.get(filename)
    # Match normalizat
    try:
        target_norm = normalize_title_for_matching(Path(filename).stem)
        for key in list(state.bookmarks_tree_cache.keys()):
            if normalize_title_for_matching(Path(key).stem) == target_norm:
                return state.bookmarks_tree_cache.get(key)
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------
# _compute_descendant_leaves
# ----------------------------------------------------------------------

def _compute_descendant_leaves(tree_info, selected_ids):
    if not tree_info or not selected_ids:
        return set()
    id_map = tree_info.get("id_map", {})
    leaf_ids = set(tree_info.get("leaf_ids", []))
    result = set()
    stack = list(selected_ids)
    while stack:
        nid = stack.pop()
        if nid in leaf_ids:
            result.add(nid)
            continue
        node = id_map.get(nid, {})
        for child_id in node.get("children_ids", []):
            stack.append(child_id)
    return result


# ----------------------------------------------------------------------
# _compute_descendants_all
# ----------------------------------------------------------------------

def _compute_descendants_all(tree_info, selected_ids):
    """Returnează toți descendenții (inclusiv nodurile selectate)."""
    if not tree_info or not selected_ids:
        return set()
    id_map = tree_info.get("id_map", {})
    result = set()
    stack = list(selected_ids)
    while stack:
        nid = stack.pop()
        if nid in result:
            continue
        result.add(nid)
        node = id_map.get(nid, {})
        for child_id in node.get("children_ids", []):
            stack.append(child_id)
    return result


# ----------------------------------------------------------------------
# _get_root_ids
# ----------------------------------------------------------------------

def _get_root_ids(tree_info):
    if not tree_info:
        return []
    nodes = tree_info.get("nodes", [])
    return [n.get("id") for n in nodes if not n.get("parent_id")]


# ----------------------------------------------------------------------
# _get_all_node_ids
# ----------------------------------------------------------------------

def _get_all_node_ids(tree_info):
    """Returnează toate ID-urile nodurilor din arbore."""
    if not tree_info:
        return []
    return [n.get("id") for n in tree_info.get("nodes", []) if n.get("id") is not None]


# ----------------------------------------------------------------------
# _get_all_parent_ids
# ----------------------------------------------------------------------

def _get_all_parent_ids(tree_info):
    """Returnează ID-urile nodurilor care au copii (pentru expand complet)."""
    if not tree_info:
        return []
    id_map = tree_info.get("id_map", {})
    return [nid for nid, node in id_map.items() if node.get("children_ids")]


# ----------------------------------------------------------------------
# _get_leaves_from_id_map
# ----------------------------------------------------------------------

def _get_leaves_from_id_map(id_map, nid):
    """Returnează toate frunzele descendente ale unui nod."""
    node = id_map.get(nid, {})
    children = node.get("children_ids", []) or []
    if not children:
        return {nid}
    result = set()
    for cid in children:
        result |= _get_leaves_from_id_map(id_map, cid)
    return result


# ----------------------------------------------------------------------
# _build_tree_choices
# ----------------------------------------------------------------------

def _build_tree_choices(tree_info, expanded_ids):
    """Construiește lista de choices pentru CheckboxGroup, cu expand/collapse."""
    if not tree_info:
        return [], []
    id_map = tree_info.get("id_map", {})
    nodes = tree_info.get("nodes", [])
    if not id_map or not nodes:
        return [], []
    expanded_ids = set(expanded_ids or [])

    roots = [n for n in nodes if not n.get("parent_id")]
    choices = []
    visible_ids = []

    def _prefix(level):
        if level <= 0:
            return ""
        # return ("|   " * (level - 1)) + "|-- "
        return ("|>>>" * (level - 1)) + "|-- "

    def _walk(node):
        nid = node.get("id")
        if nid is None:
            return
        children = node.get("children_ids", []) or []
        has_children = bool(children)
        arrow = ""
        if has_children:
            arrow = "[-] " if nid in expanded_ids else "[+] "
        label = f"{_prefix(node.get('level', 0))}{arrow}{node.get('title','')}"
        choices.append((label, str(nid)))
        visible_ids.append(nid)
        if has_children and nid in expanded_ids:
            for cid in children:
                child = id_map.get(cid)
                if child:
                    _walk(child)

    for r in roots:
        _walk(r)
    return choices, visible_ids


# ----------------------------------------------------------------------
# _compute_processing_leaf_ids
# ----------------------------------------------------------------------

def _compute_processing_leaf_ids(tree_info, ui_selected_ids, expanded_ids=None, select_all_lock_active=False):
    """Calculează frunzele care intră efectiv în rezumat.

    - În mod normal: DOAR frunzele bifate explicit.
    - Părinte colapsat: include toți copiii doar dacă toți descendenții sunt în selecție
      (ex. încărcare inițială / bifare explicită a părintelui), nu după o selecție parțială.
    """
    if not tree_info or not ui_selected_ids:
        return set()
    id_map = tree_info.get("id_map", {})
    expanded_ids = set(expanded_ids or [])
    selected_ids = {int(v) for v in ui_selected_ids if v is not None}

    result = set()
    for nid in selected_ids:
        if not (id_map.get(nid, {}).get("children_ids", []) or []):
            result.add(nid)

    for nid in selected_ids:
        children = id_map.get(nid, {}).get("children_ids", []) or []
        if not children:
            continue
        descendant_leaves = _get_leaves_from_id_map(id_map, nid)
        selected_descendant_leaves = descendant_leaves & selected_ids
        if selected_descendant_leaves:
            result |= selected_descendant_leaves
        elif nid not in expanded_ids and (
            select_all_lock_active or descendant_leaves <= selected_ids
        ):
            result |= descendant_leaves

    return result


# ----------------------------------------------------------------------
# _collect_ancestors
# ----------------------------------------------------------------------

def _collect_ancestors(tree_info, leaf_ids):
    if not tree_info:
        return set()
    id_map = tree_info.get("id_map", {})
    include = set(leaf_ids)
    for leaf_id in list(leaf_ids):
        current = id_map.get(leaf_id)
        while current and current.get("parent_id"):
            pid = current.get("parent_id")
            include.add(pid)
            current = id_map.get(pid)
    return include


# ----------------------------------------------------------------------
# build_hierarchy_summaries
# ----------------------------------------------------------------------

def build_hierarchy_summaries(tree_info, leaf_chapters, level, llm_instance, all_existing_chapters=None,
                              llm_model_name=None, criticism_model_name=None):
    """Construiește rezumate ierarhice: fiecare nod rezumă copiii direcți.
    Nodurile de același nivel sunt procesate în paralel cu ThreadPoolExecutor
    (același mecanism ca și capitolele copii) pentru a folosi GPU-ul corect.

    all_existing_chapters: lista cumulativă a TUTUROR copiilor deja rezumați
    (din toate rulările anterioare). Rezumatul fiecărui Părinte se reface din
    TOȚI copiii care au rezumat până în prezent, nu numai din cei procesați acum.
    """
    if not tree_info:
        return []
    id_map = tree_info.get("id_map", {})

    # Construim memo cumulativ:
    # 1. Pornim cu rezumatele din rulările ANTERIOARE (all_existing_chapters)
    # 2. Suprascriem/adăugăm rezumatele din rularea CURENTĂ (leaf_chapters)
    # Astfel, un Părinte cu copiii A+B (rularea 1) + copilul C (rularea 2) va
    # primi un rezumat din A+B+C, nu numai din C.
    memo = {}

    if all_existing_chapters:
        for ch in all_existing_chapters:
            nid = ch.get("node_id")
            summary = (ch.get("summary") or "").strip()
            if nid is not None and summary and not summary.startswith("⏭️"):
                memo[nid] = summary

    # Rezumatele din rularea curentă suprascriu cele vechi pentru același copil
    for ch in leaf_chapters:
        nid = ch.get("node_id")
        summary = (ch.get("summary") or "").strip()
        if nid is not None and summary and not summary.startswith("⏭️"):
            memo[nid] = summary

    # Colectăm TOȚI copiii care au rezumat (cumulativ) pentru a determina
    # care Părinți trebuie (re)procesați
    all_leaf_ids_with_summary = {nid for nid, s in memo.items() if s}
    include_ids = _collect_ancestors(tree_info, all_leaf_ids_with_summary)

    # Grupăm nodurile pe nivele (nivel 0 = root, nivel 1 = copii direcți, etc.)
    # Procesăm de la nivelul cel mai adânc spre root (bottom-up)
    nodes_by_level = {}
    for node in tree_info.get("nodes", []):
        nid = node.get("id")
        if nid not in include_ids:
            continue
        lv = node.get("level", 0)
        nodes_by_level.setdefault(lv, []).append(node)

    # ID-urile copiilor procesați în rularea curentă
    current_run_leaf_ids = {ch.get("node_id") for ch in leaf_chapters if ch.get("node_id") is not None}

    def _parent_has_new_children(node):
        """Verifică dacă vreun copil (direct sau descendent) a fost procesat în rularea curentă."""
        for cid in node.get("children_ids", []):
            if cid in current_run_leaf_ids:
                return True
            child_node = id_map.get(cid, {})
            if child_node.get("children_ids") and _parent_has_new_children(child_node):
                return True
        return False

    import multiprocessing as _mp
    max_workers = min(2, _mp.cpu_count())  # 2 workeri pentru Părinți — suficient pentru GPU fără supraîncărcare

    def _process_parent_node(node):
        """Procesează un nod Părinte — apelat din thread pool.
        Instanțiază LLM fresh în thread, la fel ca procesarea copiilor,
        pentru a garanta că Ollama folosește GPU și nu CPU.
        Rezumatul se construiește din TOȚI copiii care au rezumat în memo
        (cumulativ din toate rulările), nu numai din cei procesați acum.
        """
        from langchain_ollama import OllamaLLM as _OllamaLLM
        nid = node.get("id")
        title = node.get("title", "")
        children = node.get("children_ids", [])
        child_summaries = []
        for cid in children:
            csum = memo.get(cid, "")
            if csum:
                child_summaries.append(f"{id_map.get(cid, {}).get('title','')}: {csum}")
        if not child_summaries:
            return nid, ""
        # LLM instanțiat fresh în thread — același pattern ca process_single_chapter_fallback
        # Modelul vine din UI (llm_model_name), nu din configurarea implicită.
        _model = (llm_model_name or LLM_MODEL).strip() or LLM_MODEL
        llm_thread = _OllamaLLM(model=_model, temperature=0)
        logger.info(f"🔷 START Părinte: '{title}' ({len(child_summaries)} copii cumulativi, model={_model})")
        content = "\n\n".join(child_summaries)
        summary = summarize_chapter_adaptive(
            content=content,
            chapter_title=title,
            level=level,
            enable_criticism=False,
            llm_instance=llm_thread
        )
        logger.info(f"✅ FINAL Părinte: '{title}' (summary_len={len(summary)}, copii={len(child_summaries)})")
        live_log(f"   📊 Progres: {title} ✅ Finalizat")
        return nid, summary

    # Procesăm nivel cu nivel, de la adânc spre root
    # Un Părinte este (re)procesat NUMAI dacă are cel puțin un copil nou în rularea curentă
    for lv in sorted(nodes_by_level.keys(), reverse=True):
        nodes_at_level = nodes_by_level[lv]
        # Procesăm doar Părinții care au copii noi în această rulare
        parent_nodes = [
            n for n in nodes_at_level
            if n.get("children_ids") and _parent_has_new_children(n)
        ]
        if not parent_nodes:
            continue
        logger.info(f"🔁 Nivel {lv}: reprocessez {len(parent_nodes)} Părinți cu copii noi")

        from concurrent.futures import ThreadPoolExecutor as _HPool
        from concurrent.futures import as_completed as _as_completed
        with _HPool(max_workers=max_workers) as executor:
            futures = {executor.submit(_process_parent_node, node): node for node in parent_nodes}
            for fut in _as_completed(futures):
                try:
                    nid, summary = fut.result()
                    memo[nid] = summary
                except Exception as e:
                    node = futures[fut]
                    logger.warning(f"Eroare la rezumat Părinte '{node.get('title','')}': {e}")
                    memo[node.get("id")] = ""

    hierarchy_list = []
    for node in tree_info.get("nodes", []):
        nid = node.get("id")
        if nid not in include_ids:
            continue
        hierarchy_list.append({
            "id": nid,
            "title": node.get("title", ""),
            "level": node.get("level", 0),
            "summary": memo.get(nid, "")
        })
    return hierarchy_list
