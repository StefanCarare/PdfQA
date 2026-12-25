"""Tab-ul "Rezumate": incarcare rezumat, editare, salvare, export CSV/PDF."""

import gradio as gr

from pdfqa.config.paths import EXPORTS_FOLDER
from pdfqa.core.file_ops import open_in_file_manager
from pdfqa.export.csv_export import export_edited_summary_to_csv
from pdfqa.export.json_io import save_edited_summary_to_json
from pdfqa.export.pdf_export import export_edited_summary_to_pdf
from pdfqa.library.books import get_current_summary_book, list_available_books

def build_summaries_tab(demo, show_summaries):
    with gr.Tab("Rezumate") as summary_tab:
        gr.Markdown("## 📖 Rezumate generate")

        # Dropdown pentru selectare carte
        books_for_work = gr.Dropdown(
            label="📚 Selectează cartea pentru rezumate",
            choices=[],
            value=None,
            interactive=True,
            allow_custom_value=False
        )



        def populate_and_sync_summary():
            books = list_available_books()
            processed_books = [book['filename'] for book in books if book['has_summary']]

            current_book = get_current_summary_book()

            # Asigurăm că valoarea e validă
            if current_book in processed_books:
                selected_value = current_book
            else:
                selected_value = processed_books[0] if processed_books else None

            return gr.update(choices=processed_books, value=selected_value)




        with gr.Row():
            with gr.Column(scale=7):
                summary_btn = gr.Button("📊 Încarcă Rezumatul")
                overwrite_edited_checkbox = gr.Checkbox(
                    label="🧽 Overwrite rezumate editate (înlocuiește complet)",
                    value=False,
                    interactive=True
                )
                gr.Markdown(
                    "• **Încarcă Rezumatul** citește din `_summary.json` și `_edited.json`.<br>"
                    "• Modificările din editor apar la reîncărcare **doar după** „Salvează Modificările”.<br>"
                    "• Bifează **Overwrite** dacă vrei să ignori editările vechi și să refaci tot din ultima procesare."
                )
                summary_output = gr.Textbox(
                    label="📝 Editor Rezumat",
                    lines=30,
                    interactive=True
                )

                summary_btn.click(
                    show_summaries,
                    inputs=[books_for_work, overwrite_edited_checkbox],
                    outputs=summary_output
                )

            with gr.Column(scale=3):
                gr.Markdown("### 💾 Operații")
                save_edited_btn = gr.Button("💾 Salvează Modificările")
                save_status = gr.Textbox(label="Status", interactive=False, lines=2)

                def save_edited_summary(edited_text, selected_book):
                    if not edited_text or edited_text.strip() == "":
                        return "⚠️ Nu există text de salvat."
                    if not selected_book or selected_book == "":
                        return "⚠️ Selectează o carte mai întâi."
                    save_result = save_edited_summary_to_json(edited_text, selected_book)
                    return f"💾 {save_result}"

                save_edited_btn.click(
                    save_edited_summary,
                    inputs=[summary_output, books_for_work],
                    outputs=save_status
                )

                gr.Markdown("---")
                gr.Markdown("### 📤 Export")
                export_csv_btn = gr.Button("📄 Exportă CSV")
                export_pdf_btn = gr.Button("📑 Exportă PDF")
                open_export_folder_btn = gr.Button("📁 Deschide folderul export")
                export_status = gr.Textbox(label="Export Status", interactive=False, lines=6)
                export_actions_state = gr.State([])

                def _append_export_action(action, actions):
                    actions = actions or []
                    if action not in actions:
                        actions.append(action)
                    status_text = "\n".join(actions)
                    return status_text, actions

                def export_csv_with_status(text, actions):
                    result = export_edited_summary_to_csv(text)
                    return _append_export_action(result, actions)

                def export_pdf_with_status(text, actions):
                    result = export_edited_summary_to_pdf(text)
                    return _append_export_action(result, actions)

                export_csv_btn.click(
                    export_csv_with_status,
                    inputs=[summary_output, export_actions_state],
                    outputs=[export_status, export_actions_state]
                )

                export_pdf_btn.click(
                    export_pdf_with_status,
                    inputs=[summary_output, export_actions_state],
                    outputs=[export_status, export_actions_state]
                )

                def open_export_folder():
                    return open_in_file_manager(EXPORTS_FOLDER)

                def open_export_folder_with_status(actions):
                    result = open_export_folder()
                    return _append_export_action(result, actions)

                open_export_folder_btn.click(
                    open_export_folder_with_status,
                    inputs=[export_actions_state],
                    outputs=[export_status, export_actions_state]
                )

                def clear_export_status():
                    return "", []

                books_for_work.change(
                    fn=clear_export_status,
                    outputs=[export_status, export_actions_state]
                )


        # ACTUALIZEAZĂ CU SINCRONIZARE
        summary_tab.select(populate_and_sync_summary, outputs=books_for_work)
        demo.load(populate_and_sync_summary, outputs=books_for_work)        
