"""Tab-ul "Upload PDF": upload, selectia capitolelor, prompturi, butoane de oprire.

Functiile de procesare sunt injectate de build_ui pentru a evita un ciclu
de importuri intre aplicatie si interfata."""

from functools import partial
from pathlib import Path

import gradio as gr

from pdfqa import state
from pdfqa.chapters.tree import (
    _compute_processing_leaf_ids,
    _get_all_node_ids,
    _get_root_ids,
    _get_tree_info_for_filename,
)
from pdfqa.config.models import (
    CRITICISM_MODEL,
    LLM_MODEL,
    SUMMARY_LEVELS,
    list_available_models,
)
from pdfqa.config.paths import DATA_PDFS_DIR
from pdfqa.core.file_ops import open_in_file_manager
from pdfqa.core.logging_utils import get_all_live_logs, live_log, logger
from pdfqa.core.text_utils import make_unique_titles, normalize_title_for_matching
from pdfqa.export.checkpoint import save_manual_checkpoint
from pdfqa.library.books import get_chapter_titles_from_pdf
from pdfqa.prompts.templates import (
    DEFAULT_PROMPTS,
    PRESETS_BUILTIN_FILE,
    _parse_presets_builtin_yaml,
    _save_presets_builtin_yaml,
    get_all_preset_names,
    save_custom_presets,
    set_runtime_prompts,
)

# Capitole pe care butonul "debifeaza copiii" le-a lasat deschise chiar
# debifate. Tinut separat de tree_ui_interaction_cache ca sa NU trebuiasca
# sa atingem fiecare scriere de cache din enforce_tree_selection - acolo
# cheia noua ar fi fost uitata la primul eveniment.
_KEEP_EXPANDED = {}

# Butoanele de "debifeaza copiii" sunt create la build time, nu in handler.
# Grado ruleaza handlerele intr-un fir de lucru, fara context Blocks, deci
# un gr.Button().click(...) creat acolo ar arunca "Cannot call click outside
# of a gradio.Blocks context". Schimbam doar eticheta si vizibilitatea.
_MAX_SLOTURI_DESELECT = 10
_DESELECT_SLOTS = {}   # filename -> lista de noduri, pe sloturi
def build_upload_tab(process_uploaded_file, stop_now, stop_hard):
    chapter_selection_state = gr.State([])      # Stochează selecția curentă
    chapter_expanded_state = gr.State([])       # Stochează nodurile expandate
    with gr.Tab("Upload PDF"):
        # Gradio 5 nu permite setarea folderului de pornire al dialogului nativ
        # de fisiere (parametrul default_path nu exista), iar acesta pornește
        # de la ultima locatie folosita. De aceea oferim un buton care deschide
        # direct folderul bibliotecii, de unde se trage fisierul.
        gr.Markdown(
            f"**Cartile tale (neprocesate):** `{DATA_PDFS_DIR}`\n\n"
            "Acolo pui cartile `.pdf`, fiecare cu fisierul `.txt` de bookmark-uri "
            "cu **același nume**, langa el. Daca alegi un PDF de aici, aplicatia "
            "gaseste automat bookmark-urile.")
        with gr.Row():
            open_library_btn = gr.Button("📂 Deschide folderul bibliotecii",
                                         variant="secondary", scale=2)
            library_status = gr.Textbox(label="", interactive=False, lines=1,
                                        max_lines=2, scale=5)
        open_library_btn.click(
            lambda: open_in_file_manager(DATA_PDFS_DIR),
            outputs=library_status)
        file_input = gr.File(
            label=f"Încarcă PDF (din {DATA_PDFS_DIR.name}/)",
            file_types=[".pdf"])

        with gr.Row():
            level_dropdown = gr.Dropdown(
                label="🎚️ Viteză procesare", 
                choices=list(SUMMARY_LEVELS.values()),
                value="⚡ Rapid (minim)",
                interactive=True
            )

        # Modelele Ollama instalate local (lista e citita o singura data,
        # la pornire; daca scade la 0, raman cele implicite din config).
        _modele = list_available_models()
        with gr.Row():
            llm_model_dropdown = gr.Dropdown(
                label="🤖 Model rezumare",
                choices=_modele,
                value=LLM_MODEL if LLM_MODEL in _modele else (_modele[0] if _modele else None),
                interactive=True
            )
            criticism_model_dropdown = gr.Dropdown(
                label="🔍 Model critică",
                choices=_modele,
                value=CRITICISM_MODEL if CRITICISM_MODEL in _modele else (_modele[0] if _modele else None),
                interactive=True
            )

        # Checkbox-uri pentru control rezumate
        with gr.Row():
            gen_chapter_summaries_checkbox = gr.Checkbox(
                label="📝 Include Rezumate pe Capitole", 
                value=True,
                interactive=True
            )
            gen_book_summary_checkbox = gr.Checkbox(
                label="📚 Include Rezumat General", 
                value=True,
                interactive=True
            )
            criticism_checkbox = gr.Checkbox(
                label="🔍 Activare Criticism AI (verificare acuratețe)", 
                value=False,
                interactive=True
            )
            numbering_checkbox = gr.Checkbox(
                label="🔢 Adaugă numerotare capitole", 
                value=True,
                interactive=True
            )
        with gr.Row():
            language_dropdown = gr.Dropdown(
                label="🌐 Limba răspuns",
                choices=["Română", "English"],
                value="Română",
                interactive=True
            )

        with gr.Accordion("⚙️ Prompturi (editabile)", open=False):
            prompt_preset_dropdown = gr.Dropdown(
                label="🎛️ Preset stil (alternativă la editare)",
                choices=get_all_preset_names(),
                value="Personalizat (editabil)",
                interactive=True
            )
            author_style_checkbox = gr.Checkbox(
                label="✍️ Stil autor (aprox.)",
                value=False,
                interactive=True
            )
            author_style_prompt_box = gr.Textbox(
                label="Prompt stil autor (editabil)",
                value=DEFAULT_PROMPTS.get("author_style_prompt", ""),
                lines=3,
                interactive=True
            )
            chapter_prompt_box = gr.Textbox(
                label="Prompt rezumat capitol (editabil)",
                value=state.DEFAULT_PRESET.get("chapter_prompt", DEFAULT_PROMPTS.get("chapter_prompt", "")),
                lines=8,
                interactive=True
            )
            general_prompt_box = gr.Textbox(
                label="Prompt rezumat general (editabil)",
                value=state.DEFAULT_PRESET.get("general_prompt", DEFAULT_PROMPTS.get("general_prompt", "")),
                lines=8,
                interactive=True
            )
            criticism_prompt_box = gr.Textbox(
                label="Prompt criticism (editabil)",
                value=state.DEFAULT_PRESET.get("criticism_prompt", DEFAULT_PROMPTS.get("criticism_prompt", "")),
                lines=8,
                interactive=True
            )
            new_preset_name_box = gr.Textbox(
                label="Nume preset nou",
                value="",
                placeholder="Ex: Popularizare scurtă (my)",
                interactive=True
            )
            with gr.Row():
                save_prompts_btn = gr.Button("💾 Actualizează preset Personalizat")
                reload_prompts_btn = gr.Button("🔄 Reîncarcă prompturi")
                save_preset_btn = gr.Button("⭐ Salvează ca preset nou")
            prompts_status = gr.Textbox(label="Status prompturi", interactive=False, lines=2)

        # Secțiunea pentru selecția capitolelor - vizibilă doar când e bifat "Include Rezumate pe Capitole"
        with gr.Accordion("📋 Selectează capitolele pentru procesare", open=True, visible=False) as chapter_selection_group:
            select_all_chapters_checkbox = gr.Checkbox(
                label="☑️ Toate capitolele", 
                value=True,
                interactive=True
            )
            chapter_checkboxes = gr.CheckboxGroup(
                label="Capitole individuale",
                choices=[],
                interactive=True,
                elem_id="chapter-tree"
            )
            # Butoane "debifează copiii" - câte unul pentru fiecare capitol
            # DESCHIS. Sunt create aici, la build time; handlerul le schimbă
            # doar eticheta și vizibilitatea. Când arborele e strâns pe
            # rădăcini, toate sunt ascunse și interfața arată identic.
            deselect_header = gr.Markdown("")
            deselect_slot_btns = [
                gr.Button("...", visible=False, variant="secondary", size="sm")
                for _ in range(_MAX_SLOTURI_DESELECT)
            ]

        upload_btn = gr.Button("Procesează PDF")

        # Timeout minim/maxim (minute) - ascuns din UI
        min_timeout_minutes_input = gr.Textbox(
            label="Timeout minim per capitol (minute)",
            value="0.5",
            interactive=False,
            visible=False
        )
        max_timeout_minutes_input = gr.Textbox(
            label="Timeout maxim per capitol (minute)",
            value="30",
            interactive=False,
            visible=False
        )

        live_logs = gr.Textbox(label="📊 Progres procesare", lines=20, interactive=False)
        upload_output = gr.Textbox(label="Status procesare", lines=3)
        # timeout_output = gr.Textbox(label="⏱️ Capitole cu timeout", lines=3, interactive=False)            

        # Adaugă această linie în secțiunea de interfață, după definirea live_logs
        live_logs_timer = gr.Timer(1)  # Actualizează la fiecare secundă

        # Conectează timer-ul la funcția de actualizare loguri
        live_logs_timer.tick(get_all_live_logs, outputs=live_logs)


        # Funcție pentru gestionarea selecției "Toate capitolele"
        def toggle_all_chapters(select_all_checked, available_chapters):
            if select_all_checked:
                return gr.update(value=available_chapters if available_chapters else [])
            else:
                return gr.update(value=[])


        # Adaugă această variabilă State
        available_chapters_state = gr.State([])

        # Modifică funcția update_chapters_on_file_upload să returneze și available_chapters_state:
        def update_chapters_on_file_upload(file_obj):
            if file_obj is None:
                return (
                    gr.update(visible=False),
                    gr.update(choices=[], value=[]),
                    [],  # available chapters state
                    gr.update(value=True),
                    [],  # selection state
                    []   # expanded state
                )

            try:
                chapters = get_chapter_titles_from_pdf(file_obj.name)
                tree_info = _get_tree_info_for_filename(Path(file_obj.name).name)
                original_filename = getattr(file_obj, 'orig_name', Path(file_obj.name).name)
                state.extracted_chapters_cache[original_filename] = chapters
                # Remap tree cache to original filename if needed
                if tree_info and original_filename != Path(file_obj.name).name:
                    state.bookmarks_tree_cache[original_filename] = tree_info
                if tree_info:
                    expanded_ids = []
                    choices, visible_ids = _build_tree_choices(tree_info, expanded_ids)
                    root_ids = _get_root_ids(tree_info)
                    all_node_ids = [str(i) for i in _get_all_node_ids(tree_info)]
                    # UI: doar rădăcinile vizibile și bifate; starea internă: toate nodurile bifate
                    selected_visible = [str(i) for i in root_ids if i is not None]
                    available_values = all_node_ids
                    _KEEP_EXPANDED.pop(original_filename, None)
                    state.tree_ui_interaction_cache[original_filename] = {
                        "selected": list(all_node_ids),
                        "expanded": [],
                        "initialized": False,
                        "select_all_lock_active": True,
                        "select_all_lock_selected": list(selected_visible)
                    }
                    selected_values = selected_visible
                else:
                    display_chapters = make_unique_titles(chapters)
                    choices = display_chapters
                    selected_values = display_chapters
                    available_values = display_chapters
                    expanded_ids = []
                return (
                    gr.update(visible=True),
                    gr.update(choices=choices, value=selected_values),
                    available_values,  # available chapters state
                    gr.update(value=True),
                    all_node_ids if tree_info else selected_values,   # chapter_selection_state (toate nodurile)
                    [str(i) for i in expanded_ids]  # chapter_expanded_state
                )
            except Exception as e:
                logger.error(f"Eroare: {e}")
                return (
                    gr.update(visible=False),
                    gr.update(choices=[], value=[]),
                    [],
                    gr.update(value=True),
                    [],
                    []
                )

        # Conectările:
        # file_input.change(
            # update_chapters_on_file_upload,
            # inputs=[file_input],
            # outputs=[chapter_selection_group, chapter_checkboxes, available_chapters_state, select_all_chapters_checkbox, chapter_checkboxes, timeout_output, chapter_selection_state, chapter_expanded_state]
        # )
        def reset_chapters_ui_before_reload():
            """Resetează atomic selecția pentru a evita valori stale în CheckboxGroup."""
            return (
                gr.update(visible=False),
                gr.update(choices=[], value=[]),
                [],
                gr.update(value=True),
                [],
                []
            )

        def _chapter_filename(file_obj):
            """Extrage numele fișierului și îl CANONIZĂ.

            Aceeași carte poate ajunge cu două nume diferite (ex. cu sau
            fără paranteze în jurul ediției). Atunci cache-ul se rupe în
            două jumătăți: un handler scrie expanded=['2'], iar butonul
            citește intrarea goală a celeilalte chei - și debifează nimic.

            _get_tree_info_for_filename are deja un fallback normalizat;
            aici aplicăm același lucru pentru numele în sine, ca toți
            handlerele să folosească ACEEAȘI cheie.
            """
            raw = getattr(file_obj, 'orig_name', None)
            if not raw and isinstance(file_obj, dict):
                raw = file_obj.get("orig_name") or file_obj.get("name") or file_obj.get("path")
            if not raw and hasattr(file_obj, "name"):
                raw = getattr(file_obj, "name")
            if not raw:
                return None
            nume = Path(str(raw)).name
            cunoscute = set(state.bookmarks_tree_cache) | set(state.tree_ui_interaction_cache)
            if nume in cunoscute:
                return nume
            try:
                tinta = normalize_title_for_matching(Path(nume).stem)
                for cheie in cunoscute:
                    if normalize_title_for_matching(Path(cheie).stem) == tinta:
                        return cheie
            except Exception:  # noqa: BLE001 - nu blocam UI-ul pentru o cheie
                pass
            return nume

        def deselect_subtree_action(chapter_id, selected_values, previous_values, expanded_values, file_obj):
            """Debifează capitolul + toți descendenții lui, DAR îi lasă vizibili.

            Diferența față de debifarea obișnuită: subarborele rămâne
            expandat. Utilizatorul vede copiii nebihați și îi poate bifă
            unul câte unul, exact cum cerea.
            """
            original_filename = _chapter_filename(file_obj)
            tree_info = _get_tree_info_for_filename(original_filename) if original_filename else None
            if not tree_info or chapter_id is None:
                return gr.update(), list(selected_values or []), list(expanded_values or [])

            nid = int(chapter_id)
            cache_entry = state.tree_ui_interaction_cache.get(original_filename, {})
            # Totul in int-uri pe parcurs: cache-ul tine "expanded" ca stringuri
            # iar children_ids sunt int-uri. Daca amestecam, sorted() ar da
            # "TypeError: '<' not supported between str and int" exact cand
            # utilizatorul apasa butonul.
            raw_selected = (previous_values or []) or (cache_entry.get("selected", []) or [])
            full_selected = {int(v) for v in raw_selected if str(v).isdigit()}
            raw_expanded = (expanded_values or []) or (cache_entry.get("expanded", []) or [])
            expanded = {int(v) for v in raw_expanded if str(v).isdigit()}

            # Subarborele rămâne VIZIBIL: ținem capitolul expandat chiar debifat.
            expanded.add(nid)
            full_selected.discard(nid)
            full_selected -= _compute_descendants_all(tree_info, {nid})

            # Marcam capitolul: "ramane deschis chiar daca e debifat".
            # Altfel logica de mai jos (restrange parintele debifat) l-ar
            # strange imediat la urmatorul eveniment .change.
            _KEEP_EXPANDED[original_filename] = sorted(
                {int(x) for x in _KEEP_EXPANDED.get(original_filename, [])} | {nid}
            )

            choices, visible_ids = _build_tree_choices(tree_info, expanded)
            value_visible = [str(i) for i in visible_ids if i in full_selected]
            expanded_out = [str(v) for v in sorted(expanded)]
            selected_out = [str(i) for i in sorted(full_selected)]

            state.tree_ui_interaction_cache[original_filename] = {
                "selected": list(selected_out),
                "expanded": list(expanded_out),
                "initialized": True,
                "suppress_auto_expand_once": False,
                # Lock-ul trebuie rupt: altfel urmatorul eveniment .change
                # rescrie tot subarborele din "Toate capitolele" și anulează
                # exact ce tocmai a cerut utilizatorul.
                "select_all_lock_active": False,
                "select_all_lock_selected": [],
            }
            logger.info(
                "[DESELECT] capitol=%s ramasi=%d expanded=%s",
                nid, len(selected_out), expanded_out
            )
            return (
                gr.update(choices=choices, value=value_visible),
                selected_out,
                expanded_out,
            )

        def _capitole_deschise(original_filename):
            """(nod, eticheta) pentru fiecare capitol DESCHIS cu copii.

            Starea vine din cache-ul server-side, nu din gr.State - acesta
            nu persistă între evenimente (vezi jurnalul, previous=[]).
            """
            tree_info = _get_tree_info_for_filename(original_filename) if original_filename else None
            if not tree_info:
                return []
            id_map = tree_info.get("id_map", {})
            cache_entry = state.tree_ui_interaction_cache.get(original_filename, {})
            expanded = {int(v) for v in (cache_entry.get("expanded", []) or [])
                        if str(v).isdigit()}
            selected = {str(v) for v in (cache_entry.get("selected", []) or [])}
            titluri = []
            for nid in sorted(expanded):
                if not _has_children(id_map, nid):
                    continue
                titlu = id_map.get(nid, {}).get("title", str(nid))
                copii = _compute_descendants_all(tree_info, {nid}) - {nid}
                bifati = len({str(c) for c in copii} & selected)
                titluri.append((nid, f"🧹 Debifează copiii — {titlu} ({bifati}/{len(copii)})"))
            return titluri

        def _sloturi_deselect(file_obj):
            """Actualizează butoanele FIXE, fără să creeze componente.

            Nu putem construi gr.Button în timpul unui handler: Gradio rulează
            handlerele într-un fir de lucru, fără context Blocks, iar
            .click() ar arunca "Cannot call click outside of a gradio.Blocks
            context". De aceea butoanele există de la build time și aici se
            schimbă doar eticheta și vizibilitatea.
            """
            original_filename = _chapter_filename(file_obj)
            titluri = _capitole_deschise(original_filename)
            _DESELECT_SLOTS[original_filename or ""] = [t[0] for t in titluri]
            if not titluri:
                antet = ""
            elif len(titluri) > _MAX_SLOTURI_DESELECT:
                antet = (f"**🧹 Scoate bifele de la copiii:** "
                         f"(primele {_MAX_SLOTURI_DESELECT} din {len(titluri)})")
            else:
                antet = "**🧹 Scoate bifele de la copiii:**"

            iesiri = [gr.update(value=antet)]
            for i in range(_MAX_SLOTURI_DESELECT):
                if i < len(titluri):
                    iesiri.append(gr.update(value=titluri[i][1], visible=True))
                else:
                    iesiri.append(gr.update(visible=False))
            return iesiri

        def _click_slot(slot, selected_values, previous_values, expanded_values, file_obj):
            """Slotul i corespunde celui de-al i-lea capitol deschis.

            Nu ne bazam pe _DESELECT_SLOTS: acela a fost scris cu o runda
            in urma de un alt handler si poate fi stale. Recalculam aici,
            din aceeasi sursa ca etichetele, ca butonul sa nu depinda de
            ordinea evenimentelor.
            """
            original_filename = _chapter_filename(file_obj)
            titluri = _capitole_deschise(original_filename)
            logger.info(
                "[DESELECT_UI] click slot=%s fisier=%r deschise=%s sloturi=%s",
                slot, original_filename, [t[0] for t in titluri],
                _DESELECT_SLOTS.get(original_filename or "", []),
            )
            if slot < len(titluri):
                ui, st, ex = deselect_subtree_action(
                    titluri[slot][0], selected_values, previous_values, expanded_values, file_obj)
            else:
                cache_entry = state.tree_ui_interaction_cache.get(original_filename or "", {})
                logger.warning(
                    "[DESELECT_UI] slot %s fara capitol | tree_info=%s | cheie=%r | "
                    "cache[cheie]=%s | chei_cache=%s | chei_arbori=%s",
                    slot,
                    bool(_get_tree_info_for_filename(original_filename)),
                    original_filename,
                    {k: v for k, v in cache_entry.items()
                     if k in ("expanded", "initialized", "selected")},
                    list(state.tree_ui_interaction_cache),
                    list(state.bookmarks_tree_cache)[:3],
                )
                ui, st, ex = gr.update(), list(selected_values or []), list(expanded_values or [])
            return ui, st, ex, *_sloturi_deselect(file_obj)

        # Împachetări: funcțiile originale rămân neatinse și își păstrează
        # numărul de valori returnate, ca testele care le apelează direct
        # să nu se strice. Wrapper-ul doar adaugă butoanele la sfârșit.
        _iesiri_butoane = [deselect_header, *deselect_slot_btns]

        def enforce_tree_selection_ui(sel, prev, exp, file_obj, select_all_checked):
            ui, st, ex = enforce_tree_selection(sel, prev, exp, file_obj, select_all_checked)
            return ui, st, ex, *_sloturi_deselect(file_obj)

        def toggle_all_chapters_ui(select_all_checked, available_chapters, file_obj):
            ui, st, ex = toggle_all_chapters_with_state(select_all_checked, available_chapters, file_obj)
            return ui, st, ex, *_sloturi_deselect(file_obj)

        def load_chapters_ui(file_obj):
            out = update_chapters_on_file_upload(file_obj)
            return (*out, *_sloturi_deselect(file_obj))

        def reset_chapters_ui():
            out = reset_chapters_ui_before_reload()
            return (*out, *_sloturi_deselect(None))

        # Legarea butoanelor se face AICI, la build time - singurul loc unde
        # există context Blocks. Slotul, nu capitolul, e legat la funcție;
        # capitolul concret se citește din _DESELECT_SLOTS la apăsare.
        for _slot, _btn in enumerate(deselect_slot_btns):
            _btn.click(
                partial(_click_slot, _slot),
                inputs=[chapter_checkboxes, chapter_selection_state,
                        chapter_expanded_state, file_input],
                outputs=[chapter_checkboxes, chapter_selection_state,
                         chapter_expanded_state, *_iesiri_butoane],
                queue=False,
            )

        file_input.change(
            reset_chapters_ui,
            inputs=[],
            outputs=[chapter_selection_group, chapter_checkboxes, available_chapters_state, select_all_chapters_checkbox, chapter_selection_state, chapter_expanded_state, *_iesiri_butoane]
        ).then(
            load_chapters_ui,
            inputs=[file_input],
            outputs=[chapter_selection_group, chapter_checkboxes, available_chapters_state, select_all_chapters_checkbox, chapter_selection_state, chapter_expanded_state, *_iesiri_butoane]
        )

        def toggle_all_chapters_with_state(select_all_checked, available_chapters, file_obj):
            original_filename = _chapter_filename(file_obj)
            tree_info = _get_tree_info_for_filename(original_filename) if original_filename else None

            if tree_info:
                all_node_ids = [str(i) for i in _get_all_node_ids(tree_info)]
                root_ids = [str(i) for i in _get_root_ids(tree_info)
                            if i is not None]
                if select_all_checked:
                    # 2.2: bifează doar părinții, la fel ca la încărcare.
                    # Arborele STĂ RESTRÂNS - altfel ecranul se umple cu
                    # sute de subcapitole. Copiii rămân în selected ca
                    # implicați: bifă părinte => bifează copiii.
                    expanded_ids = set()
                    choices, visible_ids = _build_tree_choices(tree_info, expanded_ids)
                    value_visible = [str(i) for i in visible_ids]
                    full_selected = all_node_ids
                    expanded_values = []
                    cache_flags = {
                        "select_all_lock_active": True,
                        "select_all_lock_selected": list(root_ids),
                        "suppress_auto_expand_once": False,
                    }
                else:
                    # 2.1: restrânge toți părinții, debifează tot
                    expanded_ids = set()
                    choices, visible_ids = _build_tree_choices(tree_info, expanded_ids)
                    value_visible = []
                    full_selected = []
                    expanded_values = []
                    cache_flags = {
                        "select_all_lock_active": False,
                        "select_all_lock_selected": [],
                        "suppress_auto_expand_once": False,
                    }

                if original_filename:
                    _KEEP_EXPANDED.pop(original_filename, None)
                    state.tree_ui_interaction_cache[original_filename] = {
                        "selected": list(full_selected),
                        "expanded": list(expanded_values),
                        "initialized": True,
                        **cache_flags,
                    }

                return (
                    gr.update(choices=choices, value=value_visible),
                    full_selected,
                    expanded_values,
                )

            # Fără arbore bookmarks: listă plată
            if select_all_checked:
                value = available_chapters if available_chapters else []
            else:
                value = []
            expanded_values = []

            if original_filename:
                state.tree_ui_interaction_cache[original_filename] = {
                    "selected": list(value),
                    "expanded": [],
                    "initialized": True,
                    "suppress_auto_expand_once": True,
                    "select_all_lock_active": bool(select_all_checked),
                    "select_all_lock_selected": list(value) if select_all_checked else []
                }

            return gr.update(value=value), value, expanded_values

        select_all_chapters_checkbox.change(
            toggle_all_chapters_ui,
            inputs=[select_all_chapters_checkbox, available_chapters_state, file_input],
            outputs=[chapter_checkboxes, chapter_selection_state, chapter_expanded_state, *_iesiri_butoane],
            queue=False
        )        

        def enforce_tree_selection(selected_values, previous_values, expanded_values, file_obj, select_all_checked):
            """Tree-view: selecție ierarhică + expand/collapse inteligent."""
            selected_values = selected_values or []
            previous_values = previous_values or []
            expanded_values = expanded_values or []
            logger.info(
                "[TREE_EVT] in selected=%s previous=%s expanded=%s file_obj_type=%s",
                selected_values, previous_values, expanded_values, type(file_obj).__name__
            )

            if file_obj is None:
                return (
                    gr.update(), 
                    selected_values, 
                    expanded_values
                )

            # Nume canonic, ca butonul "debifeaza copiii" sa foloseasca
            # exact aceeasi cheie de cache. Cu numele brut, cele doua
            # variante (cu/fara paranteze) scriau in jumatati diferite.
            original_filename = _chapter_filename(file_obj)
            if not original_filename:
                logger.warning("enforce_tree_selection: file_obj fără nume valid; păstrez selecția curentă")
                return (
                    gr.update(),
                    selected_values,
                    expanded_values
                )

            tree_info = _get_tree_info_for_filename(original_filename)
            if not tree_info:
                return (
                    gr.update(), 
                    selected_values, 
                    expanded_values
                )

            cache_entry = state.tree_ui_interaction_cache.get(original_filename, {})
            cached_selected = cache_entry.get("selected", []) or []
            cached_expanded = cache_entry.get("expanded", []) or []
            # Capitole lasate deschise de butonul "debifeaza copiii".
            keep_expanded = {int(v) for v in _KEEP_EXPANDED.get(original_filename, [])
                             if str(v).isdigit()}
            cache_initialized = bool(cache_entry.get("initialized", False))
            suppress_auto_expand_once = bool(cache_entry.get("suppress_auto_expand_once", False))
            select_all_lock_active = bool(cache_entry.get("select_all_lock_active", False))
            select_all_lock_selected = cache_entry.get("select_all_lock_selected", []) or []
            lock_just_broken = False

            effective_previous_values = previous_values or cached_selected
            effective_expanded_values = expanded_values or cached_expanded

            # REGULA "TOATE CAPITOLELE": dacă bifa e activă și în UI sunt bifați
            # exact toți părinții, arborele rămâne RESTRÂNS - doar părinții
            # afișați, copiii selectați implicit. Identic cu încărcarea.
            #
            # Se aplică aici, înaintea oricărei logici de expandare, pentru că
            # ordinea evenimentelor nu e garantată: bifarea butonului trimite
            # simultan evenimentul .change pe CheckboxGroup, iar acolo cele 10
            # rădăcini ar apărea ca "nou adăugate" și fiecare ar deschide
            # subarborele, inundând lista cu toate nodurile.
            if select_all_checked:
                root_ids = {str(i) for i in _get_root_ids(tree_info) if i is not None}
                # EXCEPTIE: daca utilizatorul a debifat deja un parinte (selectia
                # anterioara e submultime stricta a radacinilor), rebifarea lui
                # este o actiune deliberata si trebuie sa-l deschida. Fara asta
                # regula se reinactiveaza la fiecare rebifare si subcapitolele
                # nu mai apar niciodata.
                selectat = {str(v) for v in (selected_values or [])}
                # ATENTIE: folosim effective_previous_values, NU previous_values.
                # In browser, gr.State nu persista intre evenimente - jurnalul
                # arata previous=[] la fiecare apel, inclusiv dupa ce am
                # scris o selectie noua in el. Variabila raw ar ramane vida,
                # deci utilizator_a_acionat ar fi mereu False si regula ar
                # reinghita fiecare rebifare, deschizand arborele exact cand
                # NU trebuie. effective_previous_values are deja fallback pe
                # cache (linia 403), care reflecta realitatea server-side.
                anterior = {str(v) for v in (effective_previous_values or [])}
                utilizator_a_acionat = bool(anterior) and anterior != root_ids
                if selectat and selectat == root_ids and not utilizator_a_acionat:
                    all_ids = [str(i) for i in _get_all_node_ids(tree_info)]
                    collapsed_choices, _vis = _build_tree_choices(tree_info, set())
                    logger.info(
                        "[TREE_EVT] toate_capitolele -> restrans, visible=%s full=%s",
                        sorted(root_ids, key=lambda x: int(x) if x.isdigit() else 0),
                        len(all_ids),
                    )
                    state.tree_ui_interaction_cache[original_filename] = {
                        "selected": list(all_ids),
                        "expanded": [],
                        "initialized": True,
                        "suppress_auto_expand_once": False,
                        "select_all_lock_active": True,
                        "select_all_lock_selected": sorted(
                            root_ids, key=lambda x: int(x) if x.isdigit() else 0),
                    }
                    ordered_roots = [str(i) for i in _get_root_ids(tree_info)
                                     if i is not None]
                    return (
                        gr.update(choices=collapsed_choices, value=ordered_roots),
                        all_ids,
                        [],
                    )

            # Lock-ul ține cât timp utilizatorul nu a schimbat nimic. Se
            # compară selecția BRUTĂ din eveniment, nu cea filtrată pe vizibile:
            # cât timp lock-ul ține vizibile sunt doar părinții, deci filtrul
            # ar masca orice schimbare și lock-ul nu s-ar rupe niciodată.
            lock_holds = (
                set(str(v) for v in (selected_values or []))
                == set(select_all_lock_selected)
            )

            # Cât timp lock-ul ține, arborele e definitiv RESTRÂNS: orice
            # expanded care vine de la eveniment e ignorat, fiindcă o stare
            # veche din browser ar redeschide copiii la bifarea butonului
            # "Toate capitolele".
            if select_all_lock_active and lock_holds:
                effective_expanded_values = []

            # Guard anti-stale: elimină valorile care nu există în choices curente.
            # Evită propagarea selecțiilor vechi atunci când tree-ul tocmai s-a reîncărcat.
            current_choices, current_visible_ids = _build_tree_choices(
                tree_info,
                {int(v) for v in effective_expanded_values if str(v).isdigit()}
            )
            current_visible_str = {str(v) for v in current_visible_ids}
            cleaned_selected_values = [v for v in selected_values if v in current_visible_str]
            # Se curăță DOAR valoarea venită din UI. previous_values (starea
            # internă) conține în mod legitim copii ascunși - sunt selectați, doar
            # nu vizibili - și nu trebuie filtrat. Dacă îl filtram și el, gardul
            # se declanșează la fiecare primă interacțiune și scurtcircuitează
            # logica de expandare, deci arborele nu s-ar mai deschide niciodată.
            if cleaned_selected_values != selected_values:
                logger.info(
                    "[TREE_EVT] stale_cleanup selected->%s previous->%s visible=%s lock=%s",
                    cleaned_selected_values, list(current_visible_str),
                    select_all_lock_active
                )
                full_selected = cache_entry.get("selected", []) or effective_previous_values or cleaned_selected_values
                # Cât timp lock-ul ține, arborele TREBUIE să rămână restrâns.
                # current_choices vine din expanded-ul primit de la eveniment,
                # care poate fi vechi și ar redeschide copiii.
                lock_still = bool(select_all_lock_active and lock_holds)
                if lock_still:
                    choices_out, _vis = _build_tree_choices(tree_info, set())
                    expanded_out = []
                else:
                    choices_out = current_choices
                    expanded_out = [str(v) for v in effective_expanded_values if str(v).isdigit()]
                # Scriem mereu cache-ul aici. Altfel lock-ul rămâne activ în
                # memorie după ce utilizatorul a schimbat ceva, iar o bifare
                # ulterioară care coincide din nou cu lock-ul nu s-ar mai
                # expanda. Lock-ul e unidirecțional: odată rupt, rămâne rupt.
                if original_filename:
                    state.tree_ui_interaction_cache[original_filename] = {
                        "selected": list(full_selected),
                        "expanded": list(expanded_out),
                        "initialized": True,
                        "suppress_auto_expand_once": False,
                        "select_all_lock_active": lock_still,
                        "select_all_lock_selected": list(select_all_lock_selected) if lock_still else [],
                    }
                return (
                    gr.update(choices=choices_out, value=cleaned_selected_values),
                    full_selected,
                    expanded_out
                )

            # Lock după încărcare / "Toate capitolele" colapsat: păstrăm copiii bifați în starea internă.
            # Atenție la structură: `else` trebuie atașat testului de ACTIVARE,
            # nu celui dinăuntru. Altfel, când utilizatorul schimbă ceva, blocul
            # e sărit complet și lock-ul nu e rupt niciodată - iar o bifare
            # ulterioară care coincide din nou cu el nu mai deschide arborele.
            if select_all_lock_active:
                if lock_holds:
                    full_selected = cache_entry.get("selected", []) or list(select_all_lock_selected)
                    # Alegeti EXPLICIT lista restransa, nu current_choices. Aceia
                    # se calculeaza din expanded primit de la eveniment, care poate
                    # fi vechi si ar redeschide arborele la bifarea "Toate capitolele".
                    collapsed_choices, _collapsed_visible = _build_tree_choices(tree_info, set())
                    logger.info(
                        "[TREE_EVT] select_all_lock keep-collapsed visible=%s full=%s",
                        cleaned_selected_values, full_selected
                    )
                    state.tree_ui_interaction_cache[original_filename] = {
                        "selected": list(full_selected),
                        "expanded": [],
                        "initialized": True,
                        "suppress_auto_expand_once": False,
                        "select_all_lock_active": True,
                        "select_all_lock_selected": list(select_all_lock_selected)
                    }
                    return (
                        gr.update(choices=collapsed_choices, value=cleaned_selected_values),
                        full_selected,
                        []
                    )
                else:
                    select_all_lock_active = False
                    lock_just_broken = True

            # Bootstrap guard: la încărcarea inițială Gradio poate trimite repetat
            # evenimente cu previous/expanded goale; evităm auto-expand pentru a
            # preveni oscilația vizuală (flicker) între root-only și expanded.
            if (not cache_initialized) and (not previous_values) and (not expanded_values):
                full_selected = cache_entry.get("selected", []) or cleaned_selected_values
                state.tree_ui_interaction_cache[original_filename] = {
                    "selected": list(full_selected),
                    "expanded": [],
                    "initialized": True,
                    "suppress_auto_expand_once": False,
                    "select_all_lock_active": select_all_lock_active,
                    "select_all_lock_selected": list(select_all_lock_selected)
                }
                logger.info(
                    "[TREE_EVT] bootstrap_noop visible=%s full=%s (skip auto-expand on initial load)",
                    cleaned_selected_values, full_selected
                )
                return (
                    gr.update(),
                    full_selected,
                    []
                )

            id_map = tree_info.get("id_map", {})
            visible_set_str = {str(i) for i in current_visible_ids}

            # Delta doar pe elementele vizibile (evită ștergerea copiilor ascunși la sincronizare UI)
            visible_selected = [v for v in cleaned_selected_values if v in visible_set_str]
            visible_previous = [v for v in effective_previous_values if v in visible_set_str]
            visible_selected_ids = {int(v) for v in visible_selected if str(v).isdigit()}
            visible_previous_ids = {int(v) for v in visible_previous if str(v).isdigit()}

            added_visible_ids = visible_selected_ids - visible_previous_ids
            removed_visible_ids = visible_previous_ids - visible_selected_ids
            expanded_ids = {int(v) for v in effective_expanded_values if str(v).isdigit()}

            # La prima interacțiune manuală după încărcare, renunțăm la selecția implicită
            # (toți copiii ascunși) și păstrăm doar ce e bifat vizibil în UI.
            if lock_just_broken:
                full_selected_ids = set(visible_selected_ids)
                logger.info(
                    "[TREE_EVT] lock_broken rebase full_selected=%s",
                    sorted(list(full_selected_ids))
                )
            else:
                full_selected_ids = {
                    int(v) for v in effective_previous_values if str(v).isdigit()
                }
                if not full_selected_ids and cached_selected:
                    full_selected_ids = {int(v) for v in cached_selected if str(v).isdigit()}

            logger.info(
                "[TREE_EVT] delta visible_added=%s visible_removed=%s full_before=%s",
                sorted(list(added_visible_ids)), sorted(list(removed_visible_ids)),
                sorted(list(full_selected_ids))
            )

            if not lock_just_broken:
                # 3.2: bifare părinte -> selectează toți descendenții + expandează
                if added_visible_ids:
                    for nid in added_visible_ids:
                        full_selected_ids.add(nid)
                        full_selected_ids |= _compute_descendants_all(tree_info, {nid})

                # 3.1: debifare părinte -> deselectează părintele și descendenții, fără expand
                if removed_visible_ids:
                    for nid in removed_visible_ids:
                        full_selected_ids.discard(nid)
                        full_selected_ids -= _compute_descendants_all(tree_info, {nid})
            else:
                # După rebazare, aplicăm doar expandarea pentru nodurile nou adăugate
                if added_visible_ids:
                    for nid in added_visible_ids:
                        full_selected_ids.add(nid)
                        full_selected_ids |= _compute_descendants_all(tree_info, {nid})
                if removed_visible_ids:
                    for nid in removed_visible_ids:
                        full_selected_ids.discard(nid)
                        full_selected_ids -= _compute_descendants_all(tree_info, {nid})

            # GESTIUNE EXPAND/COLLAPSE
            # Bifarea unui părinte îl expandează; debifarea îl restrânge.
            # Comportament ca în v50: copiii sunt ascunși când părintele e
            # debifat. Pentru „debifează copiii dar rămân vizibili” există
            # butonul dedicat de mai jos, nu comportamentul implicit.
            if suppress_auto_expand_once:
                suppress_auto_expand_once = False
            else:
                for nid in added_visible_ids:
                    if _has_children(id_map, nid):
                        expanded_ids.add(nid)
                    # Rebifat ->exceptia s-a terminat,revenim la normal.
                    if nid in keep_expanded:
                        keep_expanded.discard(nid)
                        _KEEP_EXPANDED[original_filename] = sorted(keep_expanded)
                for nid in removed_visible_ids:
                    # Butonul "debifeaza copiii" cere explicit sa ramana
                    # vizibili, deci nu il strangem aici.
                    if nid in keep_expanded:
                        continue
                    if _has_children(id_map, nid):
                        children_ids = _get_all_children_recursive(id_map, nid)
                        if not (full_selected_ids & children_ids):
                            expanded_ids.discard(nid)

            # Reconstruim lista de choices cu starea curentă de expand
            choices, visible_ids = _build_tree_choices(tree_info, expanded_ids)

            # UI: doar elementele vizibile care sunt în selecția completă
            final_selected_visible = [str(i) for i in visible_ids if i in full_selected_ids]
            final_full_selected = [str(i) for i in sorted(full_selected_ids)]
            final_expanded_values = [str(i) for i in sorted(expanded_ids)]

            current_visible_selected = [v for v in cleaned_selected_values if v in {str(i) for i in visible_ids}]

            # Evităm re-render inutil dacă nimic nu s-a schimbat efectiv
            if (
                final_selected_visible == current_visible_selected
                and set(final_full_selected) == {str(v) for v in effective_previous_values if str(v).isdigit()}
                and final_expanded_values == [str(v) for v in effective_expanded_values if str(v).isdigit()]
            ):
                state.tree_ui_interaction_cache[original_filename] = {
                    "selected": list(final_full_selected),
                    "expanded": list(final_expanded_values),
                    "initialized": True,
                    "suppress_auto_expand_once": suppress_auto_expand_once,
                    "select_all_lock_active": select_all_lock_active,
                    "select_all_lock_selected": list(select_all_lock_selected)
                }
                logger.info(
                    "[TREE_EVT] noop final_visible=%s final_full=%s final_expanded=%s",
                    final_selected_visible, final_full_selected, final_expanded_values
                )
                return (
                    gr.update(),
                    final_full_selected,
                    final_expanded_values
                )

            logger.info(
                "[TREE_EVT] apply_update final_visible=%s final_full=%s final_expanded=%s",
                final_selected_visible, final_full_selected, final_expanded_values
            )
            state.tree_ui_interaction_cache[original_filename] = {
                "selected": list(final_full_selected),
                "expanded": list(final_expanded_values),
                "initialized": True,
                "suppress_auto_expand_once": suppress_auto_expand_once,
                "select_all_lock_active": select_all_lock_active,
                "select_all_lock_selected": list(select_all_lock_selected)
            }
            return (
                gr.update(choices=choices, value=final_selected_visible),
                final_full_selected,
                final_expanded_values
            )

        def _has_children(id_map, node_id):
            """Verifică dacă un nod are copii."""
            node = id_map.get(node_id, {})
            return bool(node.get("children_ids", []))

        def _get_all_children_recursive(id_map, parent_id):
            """Toți copiii unui nod, recursiv."""
            children = set()
            node = id_map.get(parent_id, {})
            direct = node.get("children_ids", []) or []
            children.update(direct)
            for child_id in direct:
                children.update(_get_all_children_recursive(id_map, child_id))
            return children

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


        chapter_checkboxes.change(
            enforce_tree_selection_ui,
            inputs=[chapter_checkboxes, chapter_selection_state, chapter_expanded_state, file_input, select_all_chapters_checkbox],
            outputs=[chapter_checkboxes, chapter_selection_state, chapter_expanded_state, *_iesiri_butoane],
            preprocess=False,
            queue=False
        )

        # Eveniment pentru a ascunde/mostra selecția capitolelor
        gen_chapter_summaries_checkbox.change(
            lambda checked, file_loaded: gr.update(visible=checked and file_loaded is not None),
            inputs=[gen_chapter_summaries_checkbox, file_input],
            outputs=[chapter_selection_group]
        )

        # Funcție intermediară pentru procesare cu capitole selectate
        def process_with_selected_chapters(
            file_obj,
            selected_ui_level,
            gen_chapter_summaries_checkbox,
            gen_book_summary_checkbox,
            selected_chapters_list,
            enable_criticism,
            min_timeout_minutes,
            max_timeout_minutes,
            chapter_prompt_text,
            general_prompt_text,
            criticism_prompt_text,
            author_style_enabled,
            author_style_prompt_text,
            language_label,
            add_numbering,  # Nou!
            llm_model_name=None,
            criticism_model_name=None
        ):
            # Salvează selecția în cache
            if file_obj is not None:
                original_filename = getattr(file_obj, 'orig_name', None)
                if not original_filename and isinstance(file_obj, dict):
                    original_filename = file_obj.get("orig_name") or file_obj.get("name") or file_obj.get("path")
                if not original_filename and hasattr(file_obj, "name"):
                    original_filename = getattr(file_obj, "name")
                if original_filename:
                    original_filename = Path(str(original_filename)).name
                else:
                    original_filename = ""

                # =========================================================
                # LOGICĂ SELECȚIE IERARHICĂ (3 scenarii)
                #
                # IMPORTANT: logica ierarhică se aplică NUMAI dacă:
                #   - s-au cerut rezumate pe capitole (gen_chapter_summaries_checkbox=True)
                #   - ȘI există o selecție explicită în UI (selected_chapters_list non-gol)
                # Dacă nicio condiție nu e îndeplinită => comportament original (toate capitolele)
                #
                # Scenariul 1: Părinte selectat + copii VIZIBILI
                #   => procesăm NUMAI copiii care sunt bifați (selectați)
                #   => părintele primește rezumat din copiii selectați
                #
                # Scenariul 2: Părinte selectat + copii NEVIZIBILI (colapsați)
                #   => procesăm TOȚI copiii acelui părinte (by default)
                #   => părintele primește rezumat din toți copiii lui
                #
                # Scenariul 3: Părintele NU este selectat
                #   => nu procesăm nici părintele, nici copiii lui
                # =========================================================

                # Guard: dacă nu se cer rezumate pe capitole sau nu există selecție explicită,
                # lăsăm cache-ul gol (toate capitolele vor fi procesate — comportament original)
                has_explicit_selection = bool(selected_chapters_list)
                wants_chapter_summaries = bool(gen_chapter_summaries_checkbox)

                logger.info(f"[CACHE] filename='{original_filename}' wants_chapter_summaries={wants_chapter_summaries} has_explicit_selection={has_explicit_selection} selected_list={selected_chapters_list}")
                logger.info(f"[CACHE] cache înainte de reset: {state.selected_chapters_cache.get(original_filename, 'ABSENT')}")

                if not wants_chapter_summaries or not has_explicit_selection:
                    # Comportament original: procesăm toate capitolele
                    state.selected_chapters_cache.pop(original_filename, None)
                    logger.info("[CACHE] șters din cache — procesăm toate capitolele")
                    if not wants_chapter_summaries:
                        live_log("📋 Rezumate capitole dezactivate — procesăm fără filtrare ierarhică")
                    else:
                        live_log("📋 Nicio selecție explicită — procesăm toate capitolele")
                else:
                    tree_info = _get_tree_info_for_filename(original_filename)
                    ui_cache = state.tree_ui_interaction_cache.get(original_filename, {})
                    cache_selected = ui_cache.get("selected", []) or []
                    # chapter_selection_state este sursa principală; cache-ul doar ca fallback
                    if not selected_chapters_list and cache_selected:
                        selected_chapters_list = cache_selected
                    if tree_info and tree_info.get("id_map"):
                        ui_selected_ids = {int(v) for v in (selected_chapters_list or []) if str(v).isdigit()}

                        expanded_ids = {
                            int(v) for v in (ui_cache.get("expanded", []) or [])
                            if str(v).isdigit()
                        }
                        select_all_lock_active = bool(ui_cache.get("select_all_lock_active", False))

                        final_selected_ids = _compute_processing_leaf_ids(
                            tree_info,
                            ui_selected_ids,
                            expanded_ids=expanded_ids,
                            select_all_lock_active=select_all_lock_active,
                        )

                        state.selected_chapters_cache[original_filename] = {str(nid) for nid in final_selected_ids}
                        live_log(f"📋 Selecție ierarhică calculată: {len(final_selected_ids)} capitole frunză de procesat")
                        logger.info(
                            "[CACHE] setat %s frunze din %s ID-uri selectate (lock=%s)",
                            len(final_selected_ids), len(ui_selected_ids), select_all_lock_active
                        )
                        id_map = tree_info.get("id_map", {})
                        for nid in sorted(final_selected_ids):
                            node = id_map.get(nid, {})
                            live_log(f"   ✓ Capitol selectat: '{node.get('title', nid)}'")
                    else:
                        # Fără tree info: comportament original cu selecția din UI
                        state.selected_chapters_cache[original_filename] = set(selected_chapters_list) if selected_chapters_list else set()

            # Daca "Include Rezumate pe Capitole" este bifat dar nu exista selectie, oprim sumarizarea pe capitole
            if gen_chapter_summaries_checkbox and (not selected_chapters_list):
                gen_chapter_summaries_checkbox = False

            # Setează prompturile runtime pentru această rulare
            set_runtime_prompts(
                chapter_prompt_text,
                general_prompt_text,
                criticism_prompt_text,
                author_style_enabled,
                author_style_prompt_text,
                "en" if language_label == "English" else "ro"
            )

            # Setează variabila globală pentru numerotare
            state.add_chapter_numbering = add_numbering

            # Apelăm funcția originală de procesare
            result = process_uploaded_file(file_obj, selected_ui_level, gen_chapter_summaries_checkbox, 
                                        gen_book_summary_checkbox, enable_criticism, max_timeout_minutes, min_timeout_minutes,
                                        llm_model_name=llm_model_name, criticism_model_name=criticism_model_name)
            # process_uploaded_file returneaza un tuplu (status_msg, timeout_msg)
            # Extragem doar mesajul de status pentru upload_output (un singur Textbox)
            if isinstance(result, tuple):
                return result[0]
            return result

        def _build_tree_choices_keep_all_visible(tree_info, expanded_ids):
            """Construiește lista de choices pentru CheckboxGroup, păstrând toate nodurile vizibile."""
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
                return ("│   " * (level - 1)) + "├── "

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
                # Întotdeauna afișăm copiii pentru a permite deselectarea individuală
                for cid in children:
                    child = id_map.get(cid)
                    if child:
                        _walk(child)

            for r in roots:
                _walk(r)
            return choices, visible_ids

        def clear_logs_ui():
            return ""

        def save_prompts_ui(chapter_prompt_text, general_prompt_text, criticism_prompt_text, author_style_prompt_text):
            try:
                name = state.DEFAULT_PRESET_NAME
                builtins = state.BUILTIN_PROMPT_PRESETS.copy()
                builtins[name] = {
                    "chapter_prompt": chapter_prompt_text or "",
                    "general_prompt": general_prompt_text or "",
                    "criticism_prompt": criticism_prompt_text or ""
                }
                ok = _save_presets_builtin_yaml(PRESETS_BUILTIN_FILE, builtins)
                if ok:
                    state.BUILTIN_PROMPT_PRESETS = _parse_presets_builtin_yaml(PRESETS_BUILTIN_FILE) or builtins
                    state.DEFAULT_PRESET_NAME = next(iter(state.BUILTIN_PROMPT_PRESETS.keys()), state.DEFAULT_PRESET_NAME)
                    state.DEFAULT_PRESET = state.BUILTIN_PROMPT_PRESETS.get(state.DEFAULT_PRESET_NAME, {})
                    return f"✅ Prompturi salvate în {PRESETS_BUILTIN_FILE} (preset: {name})"
                return "❌ Nu am putut salva prompturile."
            except Exception as e:
                return f"❌ Eroare la salvare prompturi: {e}"

        def reload_prompts_ui():
            try:
                state.BUILTIN_PROMPT_PRESETS = _parse_presets_builtin_yaml(PRESETS_BUILTIN_FILE) or state.BUILTIN_PROMPT_PRESETS
                state.DEFAULT_PRESET_NAME = next(iter(state.BUILTIN_PROMPT_PRESETS.keys()), state.DEFAULT_PRESET_NAME)
                state.DEFAULT_PRESET = state.BUILTIN_PROMPT_PRESETS.get(state.DEFAULT_PRESET_NAME, state.DEFAULT_PRESET)
                return (
                    state.DEFAULT_PRESET.get("chapter_prompt", DEFAULT_PROMPTS.get("chapter_prompt", "")),
                    state.DEFAULT_PRESET.get("general_prompt", DEFAULT_PROMPTS.get("general_prompt", "")),
                    state.DEFAULT_PRESET.get("criticism_prompt", DEFAULT_PROMPTS.get("criticism_prompt", "")),
                    DEFAULT_PROMPTS.get("author_style_prompt", ""),
                    "✅ Prompturi reîncărcate"
                )
            except Exception as e:
                return ("", "", "", "", f"❌ Eroare la reîncărcare prompturi: {e}")

        def apply_prompt_preset(preset_name):
            preset = state.BUILTIN_PROMPT_PRESETS.get(preset_name)
            if preset is None:
                preset = state.CUSTOM_PROMPT_PRESETS.get(preset_name)
            if not preset:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    "ℹ️ Preset personalizat (poți edita manual)."
                )
            return (
                preset.get("chapter_prompt", ""),
                preset.get("general_prompt", ""),
                preset.get("criticism_prompt", ""),
                f"✅ Preset aplicat: {preset_name}"
            )

        def save_preset_ui(preset_name, chapter_prompt_text, general_prompt_text, criticism_prompt_text):
            name = (preset_name or "").strip()
            if not name:
                return (
                    gr.update(),
                    "❌ Numele presetului este gol."
                )
            if name == "Personalizat (editabil)":
                return (
                    gr.update(),
                    "❌ Numele presetului nu poate fi 'Personalizat (editabil)'."
                )
            custom = state.CUSTOM_PROMPT_PRESETS.copy()
            custom[name] = {
                "chapter_prompt": chapter_prompt_text or "",
                "general_prompt": general_prompt_text or "",
                "criticism_prompt": criticism_prompt_text or ""
            }
            ok = save_custom_presets(custom)
            if ok:
                state.CUSTOM_PROMPT_PRESETS = custom
                return (
                    gr.update(choices=get_all_preset_names(), value=name),
                    f"✅ Preset salvat: {name}"
                )
            return (
                gr.update(),
                "❌ Nu am putut salva presetul."
            )

        upload_btn.click(
            fn=clear_logs_ui,
            outputs=live_logs
        ).then(
            fn=process_with_selected_chapters,
            inputs=[
                file_input, 
                level_dropdown, 
                gen_chapter_summaries_checkbox, 
                gen_book_summary_checkbox, 
                chapter_selection_state,  # toate ID-urile selectate (inclusiv invizibile/colapsate)
                criticism_checkbox,  # Nou!
                min_timeout_minutes_input,
                max_timeout_minutes_input,
                chapter_prompt_box,
                general_prompt_box,
                criticism_prompt_box,
                author_style_checkbox,
                author_style_prompt_box,
                language_dropdown,
                numbering_checkbox,  # Nou!
                llm_model_dropdown,
                criticism_model_dropdown
            ],
            # outputs=[upload_output, timeout_output]
            outputs=upload_output
        ).then(
            fn=get_all_live_logs,
            outputs=live_logs
        )

        # Actualizare manuală a logurilor
        refresh_btn = gr.Button("🔄 Actualizează Loguri")
        refresh_btn.click(fn=get_all_live_logs, outputs=live_logs)

        # Buton de salvare manuală oricând
        with gr.Row():
            stop_btn = gr.Button("🛑 Oprire după capitolele curente")
            stop_hard_btn = gr.Button("🧯 Oprire imediată (oprește tot)")
            save_manual_btn = gr.Button("💾 Salvează progresul curent")
            save_status = gr.Textbox(label="Status salvare", interactive=False)

        stop_btn.click(stop_now, outputs=upload_output)
        stop_hard_btn.click(stop_hard, outputs=upload_output)
        save_manual_btn.click(save_manual_checkpoint, outputs=save_status)

        save_prompts_btn.click(
            fn=save_prompts_ui,
            inputs=[chapter_prompt_box, general_prompt_box, criticism_prompt_box, author_style_prompt_box],
            outputs=prompts_status
        )
        reload_prompts_btn.click(
            fn=reload_prompts_ui,
            outputs=[chapter_prompt_box, general_prompt_box, criticism_prompt_box, author_style_prompt_box, prompts_status]
        )
        prompt_preset_dropdown.change(
            fn=apply_prompt_preset,
            inputs=[prompt_preset_dropdown],
            outputs=[chapter_prompt_box, general_prompt_box, criticism_prompt_box, prompts_status]
        )
        save_preset_btn.click(
            fn=save_preset_ui,
            inputs=[new_preset_name_box, chapter_prompt_box, general_prompt_box, criticism_prompt_box],
            outputs=[prompt_preset_dropdown, prompts_status]
        )
