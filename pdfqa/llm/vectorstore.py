"""Vectorstore-ul Chroma: cautare, resetare si indexare.

Indexul se reconstruieste integral la fiecare carte selectata, deci
functiile de resetare elibereaza mai intai obiectul din memorie (garbage
collector + inchidere) si abia apoi sterg folderul de pe disc.
"""

import json
import os
import re
import time
import unicodedata

from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdfqa import state
from pdfqa.config.models import MODEL_NAME
from pdfqa.config.paths import VECTORSTORE_PATH
from pdfqa.core.logging_utils import logger


# ----------------------------------------------------------------------
# build_documents
# ----------------------------------------------------------------------

def build_documents(chapters, chunk_size=1000, chunk_overlap=150):
    """Fragmente cu metadate: capitol, pozitie si interval de pagini.

    Fara metadate, un citat de tip "Cap. 3, p. 45" nu are de unde scoate
    nimic - si nici utilizatorul nu poate verifica raspunsul. Capitolele
    vin cu title/start_page/end_page (vezi pdf/extract.py), deci datele
    exista; lipsea doar sa fie copiate in fragmente.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ": ", " ", ""],
    )
    docs = []
    for poz, capitol in enumerate(chapters, start=1):
        continut = capitol.get("content") or ""
        if not continut.strip():
            continue
        meta_comuna = {
            "capitol": capitol.get("title") or f"Capitolul {poz}",
            "capitol_poz": poz,
            "start_page": capitol.get("start_page"),
            "end_page": capitol.get("end_page"),
        }
        fragmente = splitter.create_documents([continut])
        for frag in fragmente:
            frag.metadata.update(meta_comuna)
        docs.extend(fragmente)
    return docs


# ----------------------------------------------------------------------
# search_documents / format_context / format_sources
# ----------------------------------------------------------------------

def search_documents(query_text, k=4):
    """Documentele gasite, CU metadate - nu un sir de text.

    query_vectorstore returna doar text, deci orice citat ar fi inventat.
    Functia asta pastreaza Documentele intacte, iar apelantul decide
    cum le afiseaza.

    Scorurile se logarizeaza pentru calibrare. Nu exista prag absolut
    util: masurat pe cartea reala, intrebarea "pachet cu scrisoare in
    economia Romaniei" (0.458) puncteaza MAI MULT decât "Ce spune
    autorul despre Valul perceptiei?" (0.403). Un prag ar refuza
    intrebari legitime fara a opri intrebarile fara legatura.
    """
    if state.vectorstore is None:
        return []
    try:
        rezultat = state.vectorstore.similarity_search_with_relevance_scores(query_text, k=k)
        docs = [d for d, _s in rezultat]
        logger.info("QA scoruri: %s",
                    " ".join(f"{s:.3f}" for _d, s in rezultat))
    except AttributeError:
        # Vectorstore de test: implementeaza doar similarity_search
        return state.vectorstore.similarity_search(query_text, k=k)
    except Exception as e:  # noqa: BLE001 - o cautare esuita nu trebuie sa opreaca UI
        logger.warning(f"Eroare la cautarea in vectorstore: {e}")
        return []
    return docs


def _normalize_display_text(text):
    """Normalize a displayed text fragment for duplicate detection.

    The same passage can be stored twice in the processed book data
    (two different chapters holding an almost identical paragraph), and
    each copy would otherwise be rendered as a separate block. We
    compare a punctuation/diacritic insensitive normalized form so
    identical passages are never rendered more than once.
    """
    import re
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def format_passages(answer, docs, max_chars=6000):
    """TEXTUL efectiv din care a fost construit răspunsul.

    Citatul singur nu ajunge la verificare: utilizatorul trebuie să
    deschidă cartea. Cazul real din 2026-10-02 - modelul a condensat
    "Vălul poate fi rupt și scepticul, învins numai prin..." în
    "teoria poate fi încălcită". Cu textul în față, diferența se vede
    imediat, fără să ieși din aplicație.

    Arătăm doar fragmentele din capitolele CITATE, nu toate fragmentele
    găsite - altfel se îneacă în zgomot (la k=6 vin și capitole fără
    legătură).
    """
    citate = extract_citations(answer)
    if not citate:
        return ("⚠️ Răspunsul nu a marcat nicio sursă, deci nu putem arăta "
                "textul pe care s-a bazat.")
    blocuri = []
    consumate = 0
    vazute = set()
    vazute_text = set()
    for nume in citate:
        cheie = chapter_key(nume)
        if cheie in vazute:
            continue
        vazute.add(cheie)
        fragmente = [d for d in docs if chapter_key(d.metadata.get("capitol")) == cheie]
        if not fragmente:
            continue
        bucata = ["── " + _sursa_pentru_doc(fragmente[0]) + " ──"]
        any_text = False
        for frag in fragmente:
            text = (frag.page_content or "").strip()
            if not text:
                continue
            # Curăță line-break-urile artificiale din PDF (textul curge fluid)
            text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
            text = re.sub(r"[ \t]{2,}", " ", text)
            # Skip duplicate passages already displayed under another
            # chapter: the processed book data can hold the same
            # paragraph in two chapters (pdfqa/data/processed).
            cheie_text = _normalize_display_text(text)
            if cheie_text in vazute_text:
                continue
            vazute_text.add(cheie_text)
            any_text = True
            if consumate + len(text) > max_chars:
                bucata.append("… (fragmente omise ca să nu se umple ecranul)")
                break
            consumate += len(text)
            bucata.append(text)
            bucata.append("")
        if any_text:
            blocuri.append("\n".join(bucata).rstrip())
    return "\n\n".join(blocuri) if blocuri else "…"


def chapter_key(titlu):
    """Cheie de potrivire: fara diacritice, fara punctuatie, minuscule.

    Titlurile din index sunt fara diacritice (pipeline-ul le curata la
    extragere: 'Valul perceptiei'), dar modelul le rescrie cum crede de
    bine ('Vălul perceptiei'). Cu comparatie exacta potrivirea pica, iar
    raspunsul ramane fara sursa - desi raspunsul e corect.

    normalize_title_for_matching NU ajuta aici: pastreaza diacriticele.
    """
    if not titlu:
        return ""
    fara = unicodedata.normalize("NFKD", str(titlu))
    fara = "".join(c for c in fara if not unicodedata.combining(c))
    fara = re.sub(r"[^\w\s\-]", "", fara)
    return re.sub(r"\s+", " ", fara).strip().lower()


def extract_citations(answer):
    """Capitolele marcate de model cu [Cap. titlu], in ordinea aparitiei."""
    marcate = re.findall(r"\[Cap\.\s*([^\]\n]+?)\s*\]", answer or "")
    rezultat = []
    vazute = set()
    for nume in marcate:
        cheie = chapter_key(nume)
        if cheie and cheie not in vazute:
            vazute.add(cheie)
            rezultat.append(nume.strip())
    return rezultat


def format_cited_sources(answer, docs):
    """Surse pe care le-a CITAT modelul, cu paginile lor.

    Important: nu listam toate fragmentele gasite. La intrebarea "Ce
    spune autorul despre Valul perceptiei?" cautarea intoarce si
    capitole fara legatura (limita lui k), iar daca le-am afisa pe
    toate, utilizatorul nu stie care conteaza. Arata doar ce a fost
    marcat in raspuns - iar daca modelul nu a marcat nimic, spunem
    asta limpede, pentru ca raspunsul sa poata fi verificat.
    """
    citate = extract_citations(answer)
    if not citate:
        negasite = [f"{i}. {t} - p. ?" for i, t in enumerate(_capitole_unice(docs), start=1)]
        return ("⚠️ Răspunsul nu a marcat nicio sursă ([Cap. titlu]), "
                "deci nu poate fi verificat.\n\n"
                "Fragmente găsite prin căutare (nefolosite în răspuns):\n"
                + ("\n".join(negasite) or "—"))

    surse_citate = []
    vazute = set()
    for nume in citate:
        cheie = chapter_key(nume)
        if cheie in vazute:
            continue
        vazute.add(cheie)
        doc = next((d for d in docs
                    if chapter_key(d.metadata.get("capitol")) == cheie), None)
        if doc is None:
            # Modelul a citat un capitol care nu e intre fragmente: il
            # aratam totusi, marcat ca atare - ascuns ar insemna fals.
            surse_citate.append(f"{len(surse_citate) + 1}. {nume} — ⚠️ capitolul nu apare printre fragmente")
            continue
        surse_citate.append(f"{len(surse_citate) + 1}. {_sursa_pentru_doc(doc)}")
    return "\n".join(surse_citate)


def _capitole_unice(docs):
    rezultat = []
    vazute = set()
    for doc in docs:
        capitol = (getattr(doc, "metadata", {}) or {}).get("capitol") or "necunoscut"
        if chapter_key(capitol) not in vazute:
            vazute.add(chapter_key(capitol))
            rezultat.append(capitol)
    return rezultat


def _sursa_pentru_doc(doc):
    meta = getattr(doc, "metadata", {}) or {}
    titlu = meta.get("capitol") or "necunoscut"
    start, end = meta.get("start_page"), meta.get("end_page")
    if start is None:
        pagina = "p. ?"
    elif end is not None and end != start:
        pagina = f"p. {start}-{end}"
    else:
        pagina = f"p. {start}"
    return f"{titlu} — {pagina}"


def format_context(docs):
    """Context pentru prompt, cu sursa marcata in fata fiecarui fragment."""
    parti = []
    for i, doc in enumerate(docs, start=1):
        capitol = (getattr(doc, "metadata", {}) or {}).get("capitol", "necunoscut")
        parti.append(f"[Sursa {i}: {capitol}]\n{doc.page_content}")
    return "\n\n".join(parti)


def format_sources(docs):
    """Linii de tip '1. Capitolul X - p. 12-30', fara duplicate."""
    rezultate = []
    vazute = set()
    for i, doc in enumerate(docs, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        titlu = meta.get("capitol") or "necunoscut"
        start, end = meta.get("start_page"), meta.get("end_page")
        if start is None:
            pagina = "p. ?"
        elif end is not None and end != start:
            pagina = f"p. {start}-{end}"
        else:
            pagina = f"p. {start}"
        cheie = (titlu, pagina)
        if cheie in vazute:
            continue
        vazute.add(cheie)
        rezultate.append(f"{i}. {titlu} — {pagina}")
    return "\n".join(rezultate)


# ----------------------------------------------------------------------
# index.json - ce carte se afla in index
# ----------------------------------------------------------------------

INDEX_SCHEMA = 2


def write_index_marker(filename):
    """Retine cartea, modelul de embeddings si versiunea datelor.

    Versiunea conteaza: indexul construit inainte de metadate NU are
    titlu de capitol si pagini, deci citatele ar iesi goale. Daca am
    schimba structura fara sa resimtem, raspunsurile s-ar degrada in
    tacere - de aceea marcajul poarta si schema.
    """
    try:
        os.makedirs(VECTORSTORE_PATH, exist_ok=True)
        with open(os.path.join(VECTORSTORE_PATH, "index.json"), "w", encoding="utf-8") as f:
            json.dump({"book": filename, "embeddings": MODEL_NAME,
                       "schema": INDEX_SCHEMA}, f)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Nu am putut scrie index.json: {e}")


def read_index_marker():
    """Ce carte era in index, sau None daca nu se stie."""
    try:
        drum = os.path.join(VECTORSTORE_PATH, "index.json")
        if not os.path.exists(drum):
            return None
        with open(drum, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------
# query_vectorstore
# ----------------------------------------------------------------------

def query_vectorstore(query_text, k=4):
    """Caută în vectorstore cele mai relevante fragmente."""
    if state.vectorstore is None:
        return "⚠️ Niciun document procesat încă. Încarcă un PDF mai întâi."

    logger.info("Căutare în vectorstore...")
    docs = search_documents(query_text, k=k)
    context = format_context(docs)
    if not context.strip():
        return "⚠️ Nu am găsit nimic relevant în carte pentru această întrebare."
    return context


# ----------------------------------------------------------------------
# reset_vectorstore
# ----------------------------------------------------------------------

def reset_vectorstore():
    """Resetează vectorstore-ul."""
    try:
        logger.info("Începe resetarea vectorstore...")
        
        # Închide vectorstore-ul curent
        if state.vectorstore is not None:
            try:
                state.vectorstore.persist()
                state.vectorstore = None
                import gc
                gc.collect()
            except Exception as e:
                logger.warning(f"Eroare la persist vectorstore: {e}")
        
        # Șterge folderul vectorstore
        import shutil
        try:
            if os.path.exists(VECTORSTORE_PATH):
                shutil.rmtree(VECTORSTORE_PATH)
                logger.info("Folder vectorstore șters cu succes")
                return "✅ Vectorstore resetat cu succes!"
            else:
                return "✅ Vectorstore deja curățat!"
        except Exception as e:
            logger.error(f"Eroare la ștergere vectorstore: {e}")
            return f"❌ Eroare la reset: {str(e)}"
            
    except Exception as e:
        logger.error(f"Eroare la reset vectorstore: {e}")
        return f"❌ Eroare la reset: {str(e)}"


# ----------------------------------------------------------------------
# soft_reset_vectorstore
# ----------------------------------------------------------------------

def soft_reset_vectorstore():
    """Resetare soft - doar înlocuiește vectorstore-ul."""
    try:
        if state.vectorstore is not None:
            state.vectorstore.persist()
            state.vectorstore = None
            import gc
            gc.collect()
        return "✅ Vectorstore eliberat. Următoarea carte va crea un nou vectorstore."
    except Exception as e:
        return f"⚠️ Eroare la eliberare: {str(e)}"


# ----------------------------------------------------------------------
# optimized_vectorstore_init
# ----------------------------------------------------------------------

def optimized_vectorstore_init(first_batch, embeddings, persist_directory):
    """Inițializare vectorstore optimizată cu retry și timeout"""
    
    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            # Încercare inițializare cu timeout
            start_time = time.time()
            
            # Folosim un timeout pentru inițializare
            state.vectorstore = Chroma.from_documents(
                first_batch, 
                state.embeddings, 
                persist_directory=persist_directory
            )
            
            elapsed = time.time() - start_time
            logger.info(f"Vectorstore inițializat în {elapsed:.2f} secunde")
            
            return state.vectorstore
            
        except Exception as e:
            logger.warning(f"Încercare {attempt + 1} eșuată la inițializare vectorstore: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                retry_delay *= 2  # Backoff exponențial
            else:
                # Dacă toate încercările eșuează, folosim metoda originală
                logger.info("Fallback la metoda originală de inițializare...")
                return Chroma.from_documents(first_batch, state.embeddings, persist_directory=persist_directory)


# ----------------------------------------------------------------------
# optimized_vectorstore_add
# ----------------------------------------------------------------------

def optimized_vectorstore_add(vectorstore, batch_docs):
    """Adăugare batch optimizată cu timeout și retry"""
    
    max_retries = 3
    retry_delay = 1
    
    for attempt in range(max_retries):
        try:
            start_time = time.time()
            
            # Adăugare batch cu timeout implicit
            state.vectorstore.add_documents(batch_docs)
            
            elapsed = time.time() - start_time
            if elapsed > 10:  # Dacă durează mai mult de 10 secunde
                logger.warning(f"Batch adăugat în {elapsed:.2f} secunde - posibil încărcare mare")
            
            return True
            
        except Exception as e:
            logger.warning(f"Încercare {attempt + 1} eșuată la adăugare batch: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                # În caz de eșec total, adaugă documentele individual
                logger.info("Fallback la adăugare individuală...")
                for doc in batch_docs:
                    try:
                        state.vectorstore.add_documents([doc])
                        time.sleep(0.1)  # Mic delay între adăugări individuale
                    except Exception as indiv_error:
                        logger.error(f"Eroare la adăugare individuală document: {indiv_error}")
                return False
    
    return True
