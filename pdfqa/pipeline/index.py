"""Faza 3 a procesarii: indexarea documentului in vectorstore.

Fragmentele se adauga in batch-uri de 300, ca sa foloseasca eficient GPU-ul.
Primul batch initializeaza vectorstore-ul, restul il completeaza.
"""
import time

from pdfqa import state
from pdfqa.config.paths import VECTORSTORE_PATH
from pdfqa.core.logging_utils import live_log
from pdfqa.llm.vectorstore import (
    build_documents,
    optimized_vectorstore_add,
    optimized_vectorstore_init,
    write_index_marker,
)

BATCH_SIZE = 300


def index_chapters_in_vectorstore(chapters_with_summaries, log_phase, log_phase_timing, book_filename=None):
    """Splituiește documentul și îl indexează în vectorstore.

    Primește log_phase / log_phase_timing din procesarea curentă, ca măsurătoarea
    de timp să rămână consistentă între faze.

    Fragmentele vin din build_documents, deci poartă titlul de capitol și
    paginile - fără ele nu există citate (vezi llm/vectorstore.py).
    """
    live_log("Actualizez vectorstore...")
    t_vs = time.time()
    document_text = "".join([ch['content'] for ch in chapters_with_summaries])
    total_length = len(document_text)
    live_log(f"📊 Document total: {total_length} caractere (~{total_length//1500} pagini)")

    live_log("🔧 Fragmentez cu metadate (capitol + pagini)")
    docs = build_documents(chapters_with_summaries)
    live_log(f"✂️ Split complet: {len(docs)} fragmente pentru indexare")

    if docs:
        # OPTIMIZARE: BATCH MAI MARI pentru GPU
        batch_size = 300  # Crescut de la 200 la 300
        total_batches = (len(docs) + batch_size - 1) // batch_size
        live_log(f"📦 Batch size optimizat: {batch_size} (total {total_batches} batch-uri)")

        if state.vectorstore is None:
            first_batch = docs[:batch_size]
            live_log(f"📥 Inițializez vectorstore (batch 1/{total_batches}, {len(first_batch)} fragmente)")
            state.vectorstore = optimized_vectorstore_init(first_batch, state.embeddings, VECTORSTORE_PATH)
            start_idx = batch_size
            current_batch = 2
        else:
            start_idx = 0
            current_batch = 1

        while start_idx < len(docs):
            batch_docs = docs[start_idx:start_idx + batch_size]
            live_log(f"📥 Adaug batch {current_batch}/{total_batches} ({len(batch_docs)} fragmente)")
            optimized_vectorstore_add(state.vectorstore, batch_docs)
            start_idx += batch_size
            current_batch += 1

        live_log("💾 Persist vectorstore pe disc...")
        state.vectorstore.persist()
        live_log("✅ Vectorstore actualizat")
        if book_filename:
            # Retinem ce carte e in index, ca dupa repornire sa nu trebuiasca
            # reindexat tot (vezi app.py: initializarea sistemului).
            write_index_marker(book_filename)
            live_log(f"📌 Index marcat pentru: {book_filename}")
        log_phase_timing("Vectorstore", t_vs)
    else:
        live_log("⚠️ Nu există fragmente de indexat. Sar peste actualizarea vectorstore.")
    log_phase("Vectorstore")

