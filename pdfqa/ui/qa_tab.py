"""Tab-ul "Întrebări și Răspunsuri": dropdown de carte, intrebare, raspuns."""

import gradio as gr
from pdfqa.core.logging_utils import logger
from pdfqa.search.term_search import open_pdf_at_first_page
from pdfqa.library.books import (
    get_current_qa_book,
    list_available_books,
    select_book_for_qa,
)

from pdfqa import state
from pdfqa.config.models import LLM_MODEL, list_available_models, validate_model_name
def build_qa_tab(demo, respond_to_question, explain_quote):
    with gr.Tab("Întrebări și Răspunsuri") as qa_tab:
        gr.Markdown("## ❓ Întrebări și Răspunsuri")

        # Dropdown corect inițializat
        pass
        def populate_and_sync_qa():
            """Populează dropdown și sincronizează cu cartea activă."""
            try:
                # logger.info("=== POPULARE QA DROPDOWN ===")

                # Obține lista de cărți
                books = list_available_books()
                processed_books = [book['filename'] for book in books if book['has_summary']]
                # logger.info(f"Cărți procesate: {len(processed_books)}")

                # Obține cartea activă
                current_book = get_current_qa_book()
                # logger.info(f"Carte activă: '{current_book}'")

                # Determină ce valoare să selectăm
                if current_book and current_book in processed_books:
                    selected_value = current_book
                    # logger.info(f"Selectăm cartea activă: {current_book}")
                elif processed_books:
                    selected_value = processed_books[0]  # Prima carte
                    # logger.info(f"Selectăm prima carte: {selected_value}")
                else:
                    selected_value = None
                    # logger.info("Nicio carte disponibilă")

                # Actualizează dropdown-ul
                result = gr.update(
                    choices=processed_books,
                    value=selected_value,
                    interactive=True
                )

                # logger.info(f"Dropdown actualizat: {len(processed_books)} opțiuni")
                return result

            except Exception as e:
                logger.error(f"Eroare în populate_and_sync_qa: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return gr.update(choices=[], value=None, interactive=True)

        # Restul componentelor QA
        with gr.Row():
            with gr.Column(scale=3):
                books_for_qa = gr.Dropdown(
                    label="📚 Cartea activă pentru întrebări",
                    choices=[],
                    value=None,
                    interactive=True,
                    allow_custom_value=False
                )
            with gr.Column(scale=1):
                qa_model_dropdown = gr.Dropdown(
                    label="🤖 Model întrebări",
                    choices=list_available_models(),
                    value=LLM_MODEL if LLM_MODEL in list_available_models() else (list_available_models()[0] if list_available_models() else None),
                )
        with gr.Column(scale=1):
                load_qa_btn = gr.Button("📂 Încarcă cartea aleasă", variant="secondary")
                open_pdf_btn = gr.Button("📖 Deschide PDF", variant="primary", size="sm")
                qa_status = gr.Textbox(label="Status", interactive=False, lines=3)

        with gr.Accordion("❓ Întrebări", open=False):
            
            with gr.Row():
                template_dd = gr.Dropdown(
                    label="💡 Șabloane de întrebare",
                    choices=[
						(
							"Analiză generală",
							"""Analizează în profunzime conținutul cărții și identifică tema, problema sau ideea centrală pe care merită să o explorezi. Explică de ce este importantă, ce întrebări încearcă să clarifice și cum o abordează autorul. Identifică ideile principale, conceptele esențiale și argumentele relevante, apoi arată cum se leagă acestea între ele și de mesajul general al cărții. Include exemple relevante, distincții conceptuale și eventuale contradicții sau ambiguități. Explică atât ceea ce afirmă autorul, cât și raționamentul care susține afirmațiile sale. Structurează răspunsul în secțiuni clare și dezvoltă fiecare idee suficient pentru a-i explica sensul și importanța. Evită rezumatele superficiale și enumerările fără explicații. Încheie cu o sinteză a principalelor concluzii, a implicațiilor lor și a întrebărilor care rămân deschise. Bazează analiza pe conținutul disponibil al cărții și precizează dacă informațiile sunt insuficiente pentru anumite concluzii."""
						),						
						(
							"Idei fundamentale",
							"""Explorează cartea pentru a identifica ideile fundamentale pe care se construiește perspectiva autorului. Selectează cele mai importante concepte, principii, ipoteze sau explicații și prezintă-le într-o ordine logică. Pentru fiecare idee, explică ce înseamnă, la ce problemă răspunde, pe ce premise se bazează și ce rol îndeplinește în argumentația generală. Arată cum se conectează ideile între ele, ce concluzii rezultă din ele și ce presupuneri ar putea necesita o examinare suplimentară. Distinge între ideile centrale ale cărții și observațiile secundare. Folosește exemple pentru a clarifica noțiunile abstracte și explică de ce fiecare idee contribuie la înțelegerea subiectului. Încheie cu o sinteză a ideilor esențiale și a relațiilor dintre ele, astfel încât cititorul să înțeleagă nu doar ce susține autorul, ci și cum se construiește perspectiva sa."""
						),						
						(
							"Argumentare",
							"""Identifică principalele argumente prin care autorul își susține ideile și concluziile. Reconstruiește raționamentul pas cu pas, pornind de la premise și presupuneri până la concluziile formulate. Explică ce dovezi sunt invocate, cum sunt interpretate și dacă susțin în mod suficient afirmațiile autorului. Distinge, acolo unde este relevant, între observații empirice, ipoteze, deducții logice, analogii și judecăți de valoare. Examinează eventualele lacune, contradicții, generalizări excesive sau premise insuficient justificate. Prezintă contraargumente relevante și explică în ce măsură acestea afectează concluziile. Adaptează analiza naturii cărții: evaluează dovezile și metodele în cazul afirmațiilor științifice și coerența logică și conceptuală în cazul argumentelor filosofice. Încheie cu o evaluare argumentată a punctelor forte, a limitelor și a gradului de convingere al raționamentului autorului."""
						),						
						(
							"Concepte și definiții",
							"""Identifică și explică principalele concepte și noțiuni specializate utilizate în carte. Selectează termenii esențiali pentru înțelegerea ideilor autorului și definește-i într-un limbaj accesibil, fără a pierde precizia. Explică relațiile dintre concepte, diferențele dintre termenii asemănători și eventualele sensuri multiple sau ambiguități. Arată cum sunt folosite noțiunile în argumentație și de ce sunt importante pentru înțelegerea cărții. Include exemple concrete, analogii sau experimente de gândire atunci când acestea clarifică ideile abstracte. Dacă există definiții concurente ori interpretări diferite în domeniul respectiv, explică distincțiile relevante și precizează care este perspectiva adoptată de autor. Încheie cu o sinteză a conceptelor esențiale și a relațiilor dintre ele, astfel încât cititorul să poată înțelege coerent vocabularul și cadrul conceptual al cărții."""
						),						
						(
							"Dovezi și exemple",
							"""Identifică dovezile, exemplele, studiile, experimentele sau experimentele de gândire cele mai relevante din carte. Explică ce încearcă autorul să demonstreze prin fiecare dintre ele, cum sunt utilizate în argumentație și cât de bine susțin concluziile propuse. În cazul afirmațiilor științifice, diferențiază între observații, rezultate experimentale, corelații, mecanisme explicative și concluzii cauzale. În cazul argumentelor filosofice, examinează rolul exemplelor, al intuițiilor și al scenariilor ipotetice. Analizează limitele dovezilor, posibilele interpretări alternative și informațiile suplimentare care ar fi necesare pentru o evaluare riguroasă. Explică dacă exemplele ilustrează doar o idee sau oferă într-adevăr un argument în favoarea ei. Nu inventa studii, date, citate sau exemple pe care cartea nu le conține. Dacă adaugi informații din afara cărții, delimitează-le clar de conținutul original. Încheie cu o evaluare a solidității dovezilor și a concluziilor pe care acestea le permit."""
						),						
						(
							"Perspective alternative",
							"""Identifică perspectiva autorului asupra principalelor probleme discutate în carte și compar-o cu alte abordări relevante din știință sau filosofie. Explică ce presupune fiecare perspectivă, ce întrebări încearcă să clarifice, pe ce argumente se bazează și la ce concluzii conduce. Evidențiază punctele de acord, diferențele fundamentale și eventualele incompatibilități. Analizează avantajele explicative și limitele fiecărei abordări, precum și condițiile în care una ar putea fi preferată alteia. Dacă autorul critică anumite poziții, reconstruiește criticile cât mai fidel și evaluează dacă acestea răspund celor mai puternice argumente ale perspectivelor respective. Nu inventa controverse și nu prezenta toate pozițiile ca fiind la fel de bine susținute. Dacă materialul disponibil nu permite identificarea unor alternative relevante, precizează acest lucru. Încheie cu o sinteză care să arate ce aduce perspectiva autorului, prin ce se diferențiază și ce întrebări rămân deschise."""
						),						
						(
							"Context și evoluție",
							"""Identifică ideile și problemele din carte a căror înțelegere beneficiază cel mai mult de un context istoric, științific sau filosofic. Explică originea lor, întrebările care au contribuit la apariția lor și contribuțiile importante care le-au influențat dezvoltarea. Arată cum s-au schimbat explicațiile, conceptele sau perspectivele de-a lungul timpului și ce descoperiri, argumente ori schimbări intelectuale au determinat aceste transformări. Explică modul în care contextul influențează perspectiva autorului și felul în care ideile sale se raportează la cele anterioare. Distinge între informațiile istorice prezentate în carte și contextul suplimentar necesar pentru clarificare. Evită să presupui că o idee este adevărată sau falsă doar pentru că aparține unei anumite epoci. Încheie prin a evidenția ce aspecte sunt bine stabilite, ce interpretări rămân controversate și cum contribuie evoluția istorică la înțelegerea actuală a ideilor discutate."""
						),						
						(
							"Implicații și consecințe",
							"""Identifică ideile din carte care au cele mai importante implicații teoretice, practice, filosofice sau sociale. Explică ce consecințe rezultă direct din argumentele autorului și care reprezintă extrapolări sau interpretări posibile. Explorează legăturile cu alte domenii ale cunoașterii, cu înțelegerea realității, cu deciziile umane sau cu societatea, atunci când acestea sunt justificate. Analizează beneficiile potențiale, limitele, riscurile și dilemele care pot apărea dacă ideile respective sunt acceptate sau aplicate. Arată ce presupuneri sunt necesare pentru a anticipa consecințele și în ce condiții concluziile ar putea fi diferite. Distinge între fapte, predicții, judecăți de valoare și speculații. Nu atribui autorului concluzii pe care acesta nu le susține explicit. Încheie cu o evaluare a implicațiilor cele mai relevante și cu întrebările care ar trebui clarificate înainte de a formula concluzii definitive."""
						),						
						(
							"Critică și limite",
							"""Evaluează critic ideile și explicațiile centrale prezentate în carte. Identifică ipotezele de bază ale autorului, condițiile în care afirmațiile sale sunt valabile și limitele perspectivelor propuse. Examinează eventualele contradicții interne, argumentele insuficient dezvoltate, conceptele ambigue și aspectele importante care ar fi putut fi omise. Analizează dacă dovezile și raționamentele susțin amploarea concluziilor și dacă există explicații alternative relevante. Prezintă cele mai puternice obiecții care pot fi formulate și explică ce răspunsuri ar putea fi date în apărarea autorului. Distinge între limitele recunoscute chiar de autor, criticile documentate din alte surse și observațiile rezultate din analiza argumentelor. Adaptează criteriile de evaluare la natura subiectului și evită atât acceptarea necritică, cât și respingerea superficială. Încheie cu o apreciere argumentată a contribuției cărții, a limitelor sale și a întrebărilor care rămân nerezolvate."""
						),						
						(
							"Sinteză și conexiuni",
							"""Construiește o imagine de ansamblu asupra ideilor și problemelor esențiale prezentate în carte. Identifică temele centrale, conceptele importante, argumentele principale și concluziile autorului, apoi integrează-le într-o explicație coerentă. Arată cum se conectează diferitele părți ale cărții, ce idei depind de altele și unde apar relații de complementaritate, tensiuni sau contradicții. Explică ce concluzii pot fi desprinse din ansamblul argumentelor și care sunt limitele acestora. Evidențiază conexiunile relevante cu alte domenii ale cunoașterii, fără a introduce asocieri artificiale sau insuficient justificate. Organizează răspunsul într-o succesiune logică, de la problemele fundamentale la explicații și concluzii. Încheie cu o sinteză a contribuției intelectuale a cărții, a ideilor pe care merită să le reținem și a întrebărilor care pot orienta explorarea ulterioară. Evită simpla enumerare sau repetare a conținutului și urmărește să explici relațiile dintre idei."""
						),						
                    ],
                    value=None,
                    interactive=True,
                )
				
				
				
            #load_template_btn = gr.Button("⬇️ Încarcă în întrebare", variant="secondary", size="sm")
            question_input = gr.Textbox(label="Întrebare", lines=3,
                                       placeholder="Scrie întrebarea ta aici...")
            submit_btn = gr.Button("▶️ Trimite întrebarea", variant="primary")
            answer_output = gr.Markdown(elem_id="answer_output_md", show_copy_button=False)
            copy_answer_btn = gr.Button("📋 Copiază răspunsul (text curat)", size="sm")
            with gr.Accordion("Detalii verificare (surse și pasaje)", open=False):
                sources_output = gr.Textbox(label="📚 Surse (capitol + pagini)",
                                            interactive=False, lines=3)
                passages_output = gr.Textbox(
                    label="📖 Textul folosit din carte (verifică aici, nu deschide cartea)",
                    interactive=False, lines=16, max_lines=24, show_copy_button=True)

        def ask_question(question):
            """respond_to_question întoarce (răspuns, surse)."""
            try:
                rezultat = respond_to_question(question)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Eroare la întrebarea: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return f"❌ Eroare: {e}", "", ""
            if isinstance(rezultat, tuple):
                if len(rezultat) >= 3:
                    return rezultat[0], rezultat[1], rezultat[2]
                return rezultat[0], rezultat[1], ""
            # Funcția veche, cu un singur rezultat
            return rezultat, "", ""

        # Dropdown-ul apelează ACELAȘI mecanism ca Bibliotecă
        # (select_book_for_qa), care setează și cartea de rezumate. Înainte
        # dropdownul era decorativ: puteai alege orice și nu se întâmpla nimic.
        def load_selected_for_qa(selected):
            if not selected:
                return "⚠️ Alege o carte din listă."
            return select_book_for_qa(selected)

        # --- Cautare exacta de termen (full-text) ---
        with gr.Accordion("🔍 Căutare termen", open=False):
            with gr.Row():
                term_input = gr.Textbox(label="Termen de cautat", lines=1,
                                        placeholder="ex: libertate")
                term_search_btn = gr.Button("Cauta termenul in carte", variant="primary")
            term_whole = gr.Checkbox(label="Cautare exacta pe cuvant intreg", value=False)
            term_pdf_link = gr.Checkbox(label="Afișează pagina în rezultat", value=True)
            with gr.Row():
                term_group = gr.Number(label="Grupare aparitii apropiate (cuvinte)", value=100, interactive=True)
                term_total_words = gr.Textbox(label="Total cuvinte in carte", interactive=False)
            term_output = gr.Markdown(elem_id="term_output_md")
            term_copy_btn = gr.Button("📋 Copiază rezultatul", size="sm")

        with gr.Accordion("💡 Explică un citat", open=False):
            gr.Markdown(
                "Introdu un citat extras din carte (de exemplu un rezultat de la "
                "„Căutare termen”) pentru a-l vedea explicat în detaliu, cu limbaj accesibil, "
                "pentru cine nu cunoaște subiectul."
            )
            quote_input = gr.Textbox(
                label="Citat de explicat",
                lines=5,
                placeholder="Copiază aici citatul din carte...",
            )
            explain_btn = gr.Button("✨ Explică citatul", variant="primary")
            explain_output = gr.Markdown(elem_id="explain_output_md")
            explain_copy_btn = gr.Button("📋 Copiază explicarea (text curat)", size="sm")
            # explain_sources = gr.Textbox(
            #     label="Sursă (capitol + pagini)",
            #     interactive=False,
            #     lines=2,
            # )

        def do_explain_quote(quote):
            """Explică un citat extras din carte, cu sursă verificabilă."""
            try:
                rezultat = explain_quote(quote)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Eroare la explicarea citatului: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return f"❌ Eroare: {e}", ""
            if isinstance(rezultat, tuple):
                if len(rezultat) >= 2:
                    return rezultat[0], rezultat[1]
                return rezultat[0], ""
            return rezultat, ""

        def do_term_search(term, whole, pdf_link, group):
            try:
                book = get_current_qa_book()
                if not book:
                    return "Selecteaza si incarca o carte mai intai.", ""
                from pdfqa.search.term_search import search_term_in_book, open_pdf_at_first_page, _find_summary_file
                import json
                total_str = ""
                sf = _find_summary_file(book)
                if sf:
                    with open(sf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    total_str = str(sum(len((ch.get("content", "") or "").split()) for ch in data.get("chapters", [])))
                result = search_term_in_book(term, book, whole_word=whole, pdf_link=pdf_link, group_distance=int(group or 100))
                return result, total_str
            except Exception as e:
                import traceback
                logger.error(f"Eroare la cautarea termenului: {e}")
                logger.error(traceback.format_exc())
                return f"Eroare: {e}", ""

        term_search_btn.click(do_term_search, inputs=[term_input, term_whole, term_pdf_link, term_group], outputs=[term_output, term_total_words])
        open_pdf_btn.click(lambda t: (open_pdf_at_first_page(get_current_qa_book(), t), None)[1], inputs=term_input, outputs=None)
        term_copy_btn.click(None, js="() => { const el = document.getElementById('term_output_md'); if (el) { navigator.clipboard.writeText(el.innerText); } }")
        copy_answer_btn.click(None, js="() => { const el = document.getElementById('answer_output_md'); if (el) { let t = el.innerText; t = t.replace(/^#{1,6}\\s*/gm, ''); t = t.replace(/\\*\\*(.*?)\\*\\*/g, '$1'); t = t.replace(/\\*(.*?)\\*/g, '$1'); t = t.replace(/^[-*]\\s+/gm, ''); navigator.clipboard.writeText(t.trim()); } }")
        explain_copy_btn.click(None, js="() => { const el = document.getElementById('explain_output_md'); if (el) { navigator.clipboard.writeText(el.innerText); } }")

        def change_qa_model(model_name):
            try:
                from pdfqa.app import build_ollama_llm
                validated = validate_model_name(model_name, LLM_MODEL)
                state.llm = build_ollama_llm(validated, temperature=0)
                return f"✅ Model întrebări: {validated}"
            except Exception as e:
                logger.error(f"Eroare setare model QA: {e}")
                return f"❌ Eroare: {e}"

        qa_model_dropdown.change(change_qa_model, inputs=qa_model_dropdown, outputs=qa_status)

        submit_btn.click(ask_question, inputs=question_input,
                         outputs=[answer_output, sources_output, passages_output])
        load_qa_btn.click(load_selected_for_qa, inputs=books_for_qa, outputs=qa_status)
        template_dd.change(lambda t: t or "", inputs=template_dd, outputs=question_input)
        # explain_btn.click(do_explain_quote, inputs=quote_input, outputs=[explain_output, explain_sources])
        explain_btn.click(do_explain_quote, inputs=quote_input, outputs=[explain_output, qa_status])

        # Actualizare la accesare tab și la pornire
        qa_tab.select(populate_and_sync_qa, outputs=books_for_qa)
        demo.load(populate_and_sync_qa, outputs=books_for_qa)
























