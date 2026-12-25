"""Biblioteca de carti: listare, selectie si starea cartii active.

Cartile sunt fisierele .pdf din uploads/. O carte este "procesata" daca
exista si fisierul {carte}.pdf_summary.json langa ea.
"""

import json
import os
import time
from pathlib import Path

from langchain_community.vectorstores import Chroma

from pdfqa import state
from pdfqa.chapters.tree import _get_tree_info_for_filename
from pdfqa.config.paths import UPLOAD_FOLDER, VECTORSTORE_PATH
from pdfqa.core.logging_utils import logger
from pdfqa.llm.vectorstore import build_documents, write_index_marker, read_index_marker
from pdfqa.pdf.extract import extract_chapters_from_pdf


# ----------------------------------------------------------------------
# list_available_books
# ----------------------------------------------------------------------

def list_available_books():
    """Listează cărțile disponibile în uploads."""
    try:
        # CAUTĂ DOAR FIȘIERELE PDF DIN uploads/
        pdf_files = list(Path(UPLOAD_FOLDER).glob("*.pdf"))
        books = []
        
        for pdf_file in pdf_files:
            # VERIFICĂ DACĂ EXISTĂ REZUMATUL CORESPUNZĂTOR
            summary_file = pdf_file.with_name(pdf_file.stem + '.pdf_summary.json')
            has_summary = summary_file.exists()
            
            # EXTRAGE INFORMAȚII DIN REZUMAT DACĂ EXISTĂ
            title = pdf_file.stem
            chapters_count = "N/A"
            processed_date = "Neprocesat"
            
            if has_summary:
                try:
                    with open(summary_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        title = data.get('filename', pdf_file.name)
                        chapters_count = len(data.get('chapters', []))
                        processed_date = data.get('processed_date', 'Procesat')
                except Exception as e:
                    logger.warning(f"Eroare la citire rezumat {summary_file}: {e}")
                    has_summary = False
            
            books.append({
                'filename': pdf_file.name,
                'title': title,
                'has_summary': has_summary,
                'chapters': chapters_count,
                'processed_date': processed_date,
                'size': f"{pdf_file.stat().st_size / 1024 / 1024:.1f} MB"
            })
        
        return sorted(books, key=lambda x: x['processed_date'], reverse=True)
        
    except Exception as e:
        logger.error(f"Eroare la listare cărți: {e}")
        return []


# ----------------------------------------------------------------------
# select_book_for_qa
# ----------------------------------------------------------------------

def select_book_for_qa(selected_filename):
    """Selectează o carte pentru QA și încarcă vectorstore-ul ei."""
    
    try:
        # VALIDARE INPUT
        if not selected_filename or selected_filename.strip() == '':
            return "⚠️ Te rog selectează un fișier din listă"
        
        logger.info(f"Încercare încărcare carte: '{selected_filename}'")
        
        # Asigură-te că avem extensia .pdf
        if not selected_filename.endswith('.pdf'):
            selected_filename = selected_filename + '.pdf'
        
        # Calea corectă către fișierul PDF
        pdf_path = Path(UPLOAD_FOLDER) / selected_filename
        logger.info(f"Selectez cartea: {pdf_path}")
        
        if not pdf_path.exists():
            return f"⚠️ Fișierul {selected_filename} nu există."
        
        # Extragem capitolele din PDF
        chapters = extract_chapters_from_pdf(pdf_path)
        
        if not chapters:
            return "⚠️ Nu s-au putut extrage capitole."

        # Sincronizează ambele sisteme
        state.current_qa_book = selected_filename
        state.current_summary_book = selected_filename      
        
        
        # Întotdeauna reconstruiește vectorstore-ul pentru cartea aleasă,
        # ca să nu rămână date din cartea anterioară.
        if state.vectorstore is not None:
            try:
                state.vectorstore._client.close()
                state.vectorstore = None
                import gc
                gc.collect()
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Eroare la închidere vectorstore: {e}")

        import shutil
        if os.path.exists(VECTORSTORE_PATH):
            try:
                shutil.rmtree(VECTORSTORE_PATH)
            except Exception as e:
                logger.warning(f"Nu s-a putut șterge folderul vechi: {e}")

        logger.info("Creare vectorstore nou...")
        docs = build_documents(chapters, chunk_overlap=200)
        new_vectorstore = Chroma.from_documents(docs, state.embeddings, persist_directory=VECTORSTORE_PATH)
        state.vectorstore = new_vectorstore
        write_index_marker(selected_filename)

        # SETEAZĂ CĂRȚILE ACTIVE
        state.current_qa_book = selected_filename
        state.current_summary_book = selected_filename
        logger.info(f"Carte activă setată: {state.current_qa_book}")

        return f"✅ Cartea '{selected_filename}' selectată pentru QA! ({len(chapters)} capitole)"
        
    except Exception as e:
        logger.error(f"Eroare la selectare carte: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return f"❌ Eroare: {str(e)}"


# ----------------------------------------------------------------------
# get_current_qa_book
# ----------------------------------------------------------------------

def get_current_qa_book():
    """Returnează cartea activă pentru QA."""
    if state.current_qa_book is not None and state.current_qa_book != "":
        return state.current_qa_book
    return ""  # Returnează string gol, nu None


# ----------------------------------------------------------------------
# get_current_summary_book
# ----------------------------------------------------------------------

def get_current_summary_book():
    """Returnează cartea activă pentru Rezumate."""
    if state.current_summary_book and state.current_summary_book != "":
        return state.current_summary_book
    return ""


# ----------------------------------------------------------------------
# get_chapter_titles_from_pdf
# ----------------------------------------------------------------------

def get_chapter_titles_from_pdf(pdf_path):
    """Obține doar titlurile capitolelor pentru checkbox-uri."""
    chapters = extract_chapters_from_pdf(pdf_path)
    try:
        pdf_name = Path(pdf_path).name
        stat = Path(pdf_path).stat()
        tree_info = _get_tree_info_for_filename(pdf_name)
        if tree_info and tree_info.get("labels"):
            state.extracted_chapters_cache[pdf_name] = tree_info.get("labels")
        else:
            state.extracted_chapters_cache[pdf_name] = [chapter['title'] for chapter in chapters]
        state.extracted_chapters_full_cache[pdf_name] = {
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "chapters": chapters
        }
    except Exception:
        pass
    tree_info = _get_tree_info_for_filename(Path(pdf_path).name)
    if tree_info and tree_info.get("labels"):
        return tree_info.get("labels")
    return [chapter['title'] for chapter in chapters]
