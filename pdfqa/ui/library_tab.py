"""Tab-ul "Bibliotecă": lista cartilor, incarcare pentru QA, reset vectorstore."""

import gradio as gr
from pdfqa.library.books import list_available_books
from pdfqa.llm.vectorstore import reset_vectorstore, soft_reset_vectorstore

def build_library_tab(demo):
    with gr.Tab("Bibliotecă"):
        gr.Markdown("## 📚 Biblioteca de cărți")

        with gr.Row():
            # PARTEA STÂNGĂ - Tabel cu cărți (OPTIMIZAT)
            with gr.Column(scale=7):
                book_list = gr.Dataframe(
                    headers=["Titlu", "Capitole", "Dimensiune", "Stare"],
                    interactive=False,
                    datatype=["str", "str", "str", "str"],
                    wrap=True
                )

                def refresh_books_list():
                    books = list_available_books()
                    data = []
                    for book in books:
                        status = "✅ Procesat" if book['has_summary'] else "⏳ Neprocesat"
                        data.append([
                            book['title'],
                            str(book['chapters']),
                            book['size'],
                            status
                        ])
                    return data

            # PARTEA DREAPTĂ - Controale (rămâne la fel)
            with gr.Column(scale=5):
                # Buton de refresh în partea de sus
                with gr.Row():
                    refresh_btn = gr.Button("🔄 Actualizează informațiile", variant="secondary")


                # Separator
                gr.Markdown("---")

                # CADRU pentru unelte administrare
                with gr.Group():
                    gr.Markdown("### 🛠 Unelte de administrare:")

                    with gr.Row():
                        reset_btn = gr.Button("🗑️ Reset Vectorstore", variant="secondary")
                        soft_reset_btn = gr.Button("⚡ Reset Soft", variant="secondary")
                        reset_output = gr.Textbox(label="Status Reset", interactive=False)

                        reset_btn.click(reset_vectorstore, outputs=reset_output)
                        soft_reset_btn.click(soft_reset_vectorstore, outputs=reset_output)

        # Instrucțiuni
        gr.Markdown("""
        **💡 Instrucțiuni:**
        - **Stânga**: Vizualizează cărțile disponibile  
        - **Dreapta sus**: Actualizează toate informațiile
        - **Dreapta**: Resetează vectorstore-ul (admin)
        """)

        # Conectare buton refresh
        def refresh_all():
            return refresh_books_list()
        refresh_btn.click(refresh_all, outputs=book_list)

        # Populare automată la pornire
        demo.load(refresh_books_list, outputs=book_list)
