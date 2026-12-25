"""Citirea PDF-ului: text, bookmark-uri si impartirea in capitole.

Sunt trei strategii, aplicate in ordine:
  1. fisierul .txt de bookmark-uri din aceeasi mapa (cea mai exacta)
  2. bookmark-urile interne ale PDF-ului (reader.outline)
  3. impartire automata in segmente de ~5000 caractere

Importanta: strategia 1 si 2 stabilesc DOAR structura (ce capitole exista, de
la ce pagina). Continutul vine intotdeauna din page.extract_text() - adica din
stratul de text al PDF-ului. Pentru un PDF scanat fara strat de text, rezulta
capitole cu continut gol; OCR-ul nu este conectat (vezi README, sectiunea 6).
"""
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from pdfqa import state
from pdfqa.config.paths import DATA_PDFS_DIR, UPLOAD_FOLDER
from pdfqa.core.logging_utils import logger
from pdfqa.core.naming import _indent_level
from pdfqa.core.text_utils import make_unique_titles, normalize_title_for_matching
from pdfqa.chapters.tree import _get_tree_info_for_filename



# ----------------------------------------------------------------------
# extract_bookmark_titles
# ----------------------------------------------------------------------

def extract_bookmark_titles(items, level=0):
    """Extrage titlurile și paginile din bookmarks."""
    titles = []
    for item in items:
        if isinstance(item, list):
            titles.extend(extract_bookmark_titles(item, level + 1))
        elif hasattr(item, 'title') and hasattr(item, 'page'):
            title = item.title
            if title and len(title.strip()) > 3 and not any(skip in title.lower() for skip in 
                ['cuprins', 'index', 'bibliografie', 'note', 'planse', 'anex', 'cover', 'multumiri']):
                try:
                    page_num = item.page.page_number if hasattr(item.page, 'page_number') else 0
                except Exception:
                    page_num = 0
                titles.append((title, page_num))
    return titles


# ----------------------------------------------------------------------
# extract_by_automatic_splitting
# ----------------------------------------------------------------------

def strip_page_headers(text):
    """Elimină linii/fragmentele de tip header/footer: '12 LIBER-ARBITRU' (nr pagină + titlu)."""
    if not text:
        return text
    import re
    # eliminare inline: "10 LIBER-ARBITRU" în mijlocul propoziției
    text = re.sub(r"[A-ZĂÂÎȘȚ\-,]{3,}(?:\s+[A-ZĂÂÎȘȚ\-,]{3,})+", "", text)
    text = re.sub(r"\d{1,4}\s+[A-ZĂÂÎȘȚ\-]{3,}(?:\s+[A-ZĂÂÎȘȚ\-]{3,})*", "", text)
    text = re.sub(r"[A-ZĂÂÎȘȚ\-,]{3,}(?:\s+[A-ZĂÂÎȘȚ\-,]{3,})*\s+\d{1,4}", "", text)
    out = []
    for ln in text.split("\n"):
        s = ln.strip()
        m = re.match(r"^\d{1,4}\s+[A-ZĂÂÎȘȚ\- ]{3,}$", s)
        if m:
            letters = [c for c in s if c.isalpha()]
            if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8:
                continue
        out.append(ln)
    return "\n".join(out)
def extract_by_automatic_splitting(reader):
    """Împarte automat documentul în capitole."""
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += strip_page_headers(text) + "\n"
    
    if not full_text.strip():
        return []
    
    # Împărțire pe segmente de ~5000 caractere
    chunk_size = 5000
    chunks = []
    for i in range(0, len(full_text), chunk_size):
        chunks.append(full_text[i:i+chunk_size])
    
    chapters = []
    for i, chunk in enumerate(chunks):
        chapters.append({
            'title': f"Secțiune {i+1}",
            'content': chunk,
            'start_page': 0,
            'end_page': len(reader.pages)
        })
    
    return chapters


# ----------------------------------------------------------------------
# _slice_text_by_titles
# ----------------------------------------------------------------------

def _slice_text_by_titles(page_texts, cur_title, nxt_title):
    """Returnează textul strict de la prima linie care conține titlul curent
    până înainte de prima linie care conține titlul următor (exclusive).

    Acest lucru asigură că un capitol nu preia idee din capitolul următor
    atunci când ambele titluri apar pe aceeași pagină sau pe pagini consecutive
    inclusions în intervalul de extrage.

    Dacă nu se găsesc titlurile, returnează textul neschimbat.
    """
    if not page_texts:
        return ""
    def norm(s):
        return re.sub(r'\s+', ' ', s or "").strip().lower()
    cur_norm = norm(cur_title)
    nxt_norm = norm(nxt_title) if nxt_title else None

    # Reconstruiește fluxul de linii pe toate paginile incluse
    all_lines = []
    for pt in page_texts:
        all_lines.extend(pt.split("\n"))

    cur_idx = -1
    for i, ln in enumerate(all_lines):
        ln_n = norm(ln)
        if cur_norm and (cur_norm == ln_n or cur_norm in ln_n or ln_n in cur_norm):
            cur_idx = i
            break

    if cur_idx < 0:
        return "\n".join(all_lines)

    if nxt_norm:
        nxt_idx = -1
        for i in range(cur_idx + 1, len(all_lines)):
            ln_n = norm(all_lines[i])
            if nxt_norm == ln_n or nxt_norm in ln_n or ln_n in nxt_norm:
                nxt_idx = i
                break
        if nxt_idx >= 0:
            return "\n".join(all_lines[cur_idx:nxt_idx])

    return "\n".join(all_lines[cur_idx:])


# ----------------------------------------------------------------------
# extract_from_pdf_bookmarks
# ----------------------------------------------------------------------

def extract_from_pdf_bookmarks(reader):
    """Extrage capitole din bookmarks PDF."""
    try:
        outlines = reader.outline
        if not outlines:
            return []
            
        chapters = []
        chapter_info = extract_bookmark_titles(outlines)
        
        if chapter_info:
            for i, (title, start_page) in enumerate(chapter_info):
                end_page = chapter_info[i+1][1] if i+1 < len(chapter_info) else len(reader.pages)
                
                page_texts = []
                nxt_title = chapter_info[i + 1][0] if i + 1 < len(chapter_info) else None
                for page_num in range(start_page, min(end_page + 1, len(reader.pages))):
                    if page_num < len(reader.pages):
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            page_texts.append(strip_page_headers(text))
                chapter_text = _slice_text_by_titles(page_texts, title, nxt_title)
                if len(chapter_text.strip()) > 100:
                    chapters.append({
                        'title': title,
                        'content': chapter_text,
                        'start_page': start_page,
                        'end_page': end_page
                    })
        return chapters
    except Exception:
        logger.warning("Eroare la extragerea bookmark-urilor, se intoarce lista vida")
        return []


# ----------------------------------------------------------------------
# extract_from_bookmarks_file
# ----------------------------------------------------------------------

def extract_from_bookmarks_file(bookmarks_file_path, reader):
    """Extrage capitole din fișier bookmarks.txt cu filtrare inteligentă."""
    stop_encountered = False
    
    try:
        logger.info("=== PROCESARE BOOKMARKS.TXT ===")
        logger.info(f"Fișier: {bookmarks_file_path}")
        
        chapters = []
        with open(bookmarks_file_path, 'r', encoding='utf-8') as f:
            lines_raw = [line.rstrip("\n") for line in f.readlines()]
            lines = [line for line in lines_raw if line.strip()]
        
        logger.info(f"Linii citite: {len(lines)}")
        
        # Titluri de ignorat
        skip_titles = {
            'cover',
            'cuprins', 'cuprinsul',
            'postcarte',
            'multumiri',  # diacritics normalized
            'note', 'indice', 'final', 'credite', 'bibliografie'
        }

        def normalize_title_for_skip(t):
            if not t:
                return ""
            # Lowercase + remove diacritics
            t = t.strip().lstrip('\ufeff').lower()
            t = ''.join(ch for ch in unicodedata.normalize('NFD', t) if unicodedata.category(ch) != 'Mn')
            return t
        
        # Marker special pentru oprirea extragerii capitolelor
        
        chapter_data = []
        tree_nodes = []
        tree_stack = []
        node_id_seq = 0
        stop_page = None  # Pagina unde să ne oprim
        last_parsed_page_num = None  # Ultima pagină validă citită din bookmarks
        start_numbering_node_id = None
        start_numbering_pending = False

        def extract_page_number_from_line(raw_line):
            cleaned = re.sub(r'<\s*(stop|sfarsit)\s*>', '', raw_line, flags=re.IGNORECASE).strip()
            if not cleaned:
                return None
            page_str_local = None
            if '\t' in cleaned:
                _, page_str_local = cleaned.rsplit('\t', 1)
            elif ',' in cleaned:
                _, page_str_local = cleaned.rsplit(',', 1)
            else:
                parts_local = cleaned.split()
                if len(parts_local) > 1 and parts_local[-1].isdigit():
                    page_str_local = parts_local[-1]
            if not page_str_local:
                return None
            try:
                return int(page_str_local.strip())
            except ValueError:
                return None
        
        for i, line in enumerate(lines):
            logger.info(f"Linia {i+1}: '{line}'")
            if stop_encountered:
                continue  # Ignoră tot ce e după <stop>
            
            # Verificăm markerii speciali oriunde în linie
            line_lower = line.lower().strip()
            has_stop_marker = bool(re.search(r'<\s*(stop|sfarsit)\s*>', line_lower))
            has_start_nb_marker = bool(re.search(r'<\s*start-nb\s*>', line_lower))
            line_for_parse = re.sub(r'<\s*(stop|sfarsit|start-nb)\s*>', '', line, flags=re.IGNORECASE).strip()
            if has_start_nb_marker:
                start_numbering_pending = True
                logger.info("  Găsit marker START-NB: numerotarea va începe de la primul capitol valid următor.")
            if has_stop_marker:
                logger.info(f"  Găsit marker STOP în linie: '{line}'")
                # Dacă markerul e pe linie separată fără pagină, folosim pagina
                # din prima linie validă următoare (capitolul de după STOP).
                if not line_for_parse:
                    next_page_num = None
                    for j in range(i + 1, len(lines)):
                        next_page_num = extract_page_number_from_line(lines[j])
                        if next_page_num is not None:
                            break
                    stop_page = next_page_num if next_page_num is not None else last_parsed_page_num
                    stop_encountered = True
                    logger.info(f"  Setat punct de oprire la pagina: {stop_page}")
                    continue
            
            # Încercăm mai multe separatoare
            title, page_num = None, None
            # Curățăm tab-urile de padding de la finalul liniei (fișierele de bookmarks
            # din Excel/TSV au adesea coloane goale la dreapta: "Titlu\t370\t\t\t\t")
            # Lucrăm pe segmentele non-goale separate prin tab
            if '\t' in line_for_parse:
                parts_tab = [p for p in line_for_parse.split('\t') if p.strip()]
                if len(parts_tab) >= 2 and parts_tab[-1].strip().isdigit():
                    page_str = parts_tab[-1].strip()
                    # Titlul e tot ce e înainte de numărul de pagină (primul segment non-gol)
                    # Dar trebuie să păstrăm indentarea originală pentru _indent_level,
                    # deci reconstructăm cu tab-urile de indentare originale
                    title_clean = parts_tab[0] if len(parts_tab) == 2 else '\t'.join(parts_tab[:-1])
                    # Adăugăm înapoi indentarea originală (tab-urile de la început)
                    indent_prefix = line_for_parse[:len(line_for_parse) - len(line_for_parse.lstrip('\t'))]
                    title = indent_prefix + title_clean
                    logger.info(f"  Separat prin TAB (cu cleanup padding): '{title}' | '{page_str}'")
            elif ',' in line_for_parse:
                # Folosim virgula ca separator titlu/pagină DOAR dacă partea dreaptă e numerică.
                # Altfel (ex: "Wolfram von Eschenbach, Parzival   73") cădem pe fallback.
                left, right = line_for_parse.rsplit(',', 1)
                if right.strip().isdigit():
                    title, page_str = left, right
                    logger.info(f"  Separat prin VIRGULĂ: '{title}' | '{page_str}'")
                else:
                    parts = line_for_parse.strip().split()
                    if len(parts) > 1 and parts[-1].isdigit():
                        title = ' '.join(parts[:-1])
                        page_str = parts[-1]
                        logger.info(f"  VIRGULĂ în titlu, fallback SPAȚII: '{title}' | '{page_str}'")
                    else:
                        logger.info("  Virgula există, dar fără pagină validă după separator")
            else:
                # Presupunem că ultimul cuvânt e numărul paginii
                parts = line_for_parse.strip().split()
                if len(parts) > 1 and parts[-1].isdigit():
                    title = ' '.join(parts[:-1])
                    page_str = parts[-1]
                    logger.info(f"  Separat prin SPAȚII: '{title}' | '{page_str}'")
                else:
                    logger.info("  Linie invalidă, ignorată")
                    if has_stop_marker:
                        next_page_num = None
                        for j in range(i + 1, len(lines)):
                            next_page_num = extract_page_number_from_line(lines[j])
                            if next_page_num is not None:
                                break
                        stop_page = next_page_num if next_page_num is not None else last_parsed_page_num
                        stop_encountered = True
                        logger.info(f"  Marker STOP fără pagină. Setat stop_page la: {stop_page}")
                    continue
            
            if title and page_str:
                title = title.strip()
                try:
                    page_num = int(page_str.strip())  # Păstrăm numărul original din bookmarks
                    last_parsed_page_num = page_num
                    logger.info(f"  Pagina din bookmarks: {page_num}")
                except ValueError:
                    logger.info(f"  Eroare conversie pagină: '{page_str}'")
                    continue
                
                # Verificăm dacă e marker de stop
                if has_stop_marker or title.lower() in ['<stop>', '<sfarsit>']:
                    stop_encountered = True
                    stop_page = page_num
                    logger.info(f"  Setat punct de oprire la pagina: {page_num}")
                    continue
                
                # Filtrăm titlurile nedorite
                title_norm = normalize_title_for_skip(title)
                should_skip = title_norm in skip_titles
                logger.info(f"  Titlu: '{title}' | Skip: {should_skip}")
                
                if not should_skip and len(title) >= 1:
                    chapter_data.append((title, page_num))
                    logger.info(f"  ADĂUGAT: {title} (pagina {page_num})")
                    # Tree node
                    level = _indent_level(line)
                    node_id_seq += 1
                    node = {
                        "id": node_id_seq,
                        "title": title,
                        "level": level,
                        "page": page_num,
                        "children_ids": []
                    }
                    # găsește părintele în stack
                    while len(tree_stack) > level:
                        tree_stack.pop()
                    if level > 0 and tree_stack:
                        parent = tree_stack[-1]
                        node["parent_id"] = parent["id"]
                        parent["children_ids"].append(node["id"])
                    else:
                        node["parent_id"] = None
                    tree_stack.append(node)
                    tree_nodes.append(node)
                    if start_numbering_pending and start_numbering_node_id is None:
                        start_numbering_node_id = node["id"]
                        start_numbering_pending = False
                        logger.info(f"  START-NB activat de la node_id={start_numbering_node_id} ('{title}')")
                else:
                    logger.info(f"  IGNORAT: {title}")
                    # Dacă e o secțiune de note sau similară, o considerăm punct de oprire
                    if title_norm in ['note', 'indice', 'final']:
                        stop_page = page_num
                        logger.info(f"  Setat automat punct de oprire la {title}: {page_num}")
        
        logger.info(f"Capitole valide identificate: {len(chapter_data)}")
        
        if not chapter_data:
            logger.warning("Nu s-au găsit capitole valide")
            return []
 
        logger.info("=== EXTRAGERE CONȚINUT CAPITOLE ===")
        
        # compute end pages for nodes (based on next node at same/higher level)
        node_end_map = {}
        for idx, node in enumerate(tree_nodes):
            end_page_bookmarks = None
            for j in range(idx + 1, len(tree_nodes)):
                if tree_nodes[j]["level"] <= node["level"]:
                    end_page_bookmarks = tree_nodes[j]["page"]
                    break
            if end_page_bookmarks is None:
                end_page_bookmarks = stop_page if stop_page is not None else len(reader.pages) + 1
            node_end_map[node["id"]] = end_page_bookmarks

        def extract_chapter_content(chapter_info):
            """Extrage conținutul unui capitol (secvential, fara threads)"""
            node_id, title, start_page_bookmarks, next_title, next_start_page_bookmarks = chapter_info

            def _norm_find(haystack, needle):
                if not haystack or not needle:
                    return -1
                # Căutare tolerantă (spații multiple / case-insensitive)
                h = re.sub(r'\s+', ' ', haystack).lower()
                n = re.sub(r'\s+', ' ', needle).lower()
                return h.find(n)

            def _slice_same_page(page_text, cur_title, nxt_title):
                if not page_text:
                    return ""
                # Preferăm să tăiem între titluri dacă le găsim în aceeași pagină
                i1 = _norm_find(page_text, cur_title)
                if i1 < 0:
                    return page_text
                if not nxt_title:
                    return page_text[i1:]
                # Căutăm următorul titlu după primul
                tail = page_text[i1 + len(cur_title):]
                j = _norm_find(tail, nxt_title)
                if j < 0:
                    return page_text[i1:]
                return page_text[i1:i1 + len(cur_title) + j]

            # Determinăm pagina de sfârșit (pe baza structurii ierarhice)            # Determinăm pagina de sfârșit (pe baza structurii ierarhice)
            end_page_bookmarks = node_end_map.get(node_id, stop_page if stop_page is not None else len(reader.pages) + 1)

            # Ajustăm pentru că PDF pages încep de la 0, dar bookmarks de la 1
            start_page_pdf = start_page_bookmarks - 1
            end_page_pdf = end_page_bookmarks - 1
            
            include_next_start_page = False
            try:
                if next_start_page_bookmarks is not None and int(next_start_page_bookmarks) == int(end_page_bookmarks):
                    include_next_start_page = True
            except Exception:
                include_next_start_page = False

            logger.info(f"Capitol: '{title}' (pag. {start_page_bookmarks} - {end_page_bookmarks-1})")
            
            # Extrage textul paginilor capitolului
            chapter_text = ""
            processed_pages = 0

            # Limităm procesarea la paginile disponibile
            actual_end_page = min(end_page_pdf + (1 if include_next_start_page else 0), len(reader.pages))
            # În mod normal, capătul este exclusiv; dacă bookmarks indică același start/end,
            # extragem măcar pagina de start ca să nu pierdem capitolele care încep pe aceeași pagină.
            page_texts = []
            if start_page_pdf >= 0 and start_page_pdf < len(reader.pages):
                # interval exclusiv [start, actual_end_page); dacă e gol, includem start_page_pdf
                page_range = range(start_page_pdf, actual_end_page) if start_page_pdf < actual_end_page else range(start_page_pdf, min(start_page_pdf + 1, len(reader.pages)))
                for page_num in page_range:
                    try:
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            page_texts.append(strip_page_headers(text))
                            processed_pages += 1
                    except Exception as e:
                        logger.warning(f"Eroare extragere pagină {page_num} pentru capitolul '{title}': {e}")
                        continue

            # Tăiere strict pe nivel de linii între titlul curent și următorul
            chapter_text = _slice_text_by_titles(page_texts, title, next_title)

                # CALCULĂM NUMĂRUL REAL DE PAGINI DIN BOOKMARKS
            actual_pages = end_page_bookmarks - start_page_bookmarks
            
            logger.info(f"  Pagini procesate: {processed_pages}")
            logger.info(f"  Pagini din bookmarks: {actual_pages}")
            logger.info(f"  Lungime text: {len(chapter_text)} caractere")
            
            return {
                'title': title,
                'content': chapter_text,
                'start_page': start_page_bookmarks,
                'end_page': end_page_bookmarks,
                'bookmark_pages': actual_pages,
                'processed_pages': processed_pages,
                'node_id': node_id
            }
        
        # Extragerea continutului se face SECVENTIAL, intentionat.
        # pypdf nu este thread-safe cand se foloseste un singur PdfReader
        # comun, iar extragerea in paralel producea rezultate nedeterministe:
        # 3 capitole din 178 difereau intre doua rulari identice.
        # Gainul de viteza al thread-urilor era oricum ~0, pentru ca pypdf
        # este Python pur si tine GIL-ul (masurat: 1,03x pe 486 pagini).
        chapters = []
        
        # extragem doar frunzele (leaf nodes)
        node_ids_with_children = {n["id"] for n in tree_nodes if n.get("children_ids")}
        leaf_nodes = [n for n in tree_nodes if n["id"] not in node_ids_with_children]
        leaf_chapter_data = []
        for idx, n in enumerate(leaf_nodes):
            next_leaf = leaf_nodes[idx + 1] if idx + 1 < len(leaf_nodes) else None
            leaf_chapter_data.append((
                n["id"],
                n["title"],
                n["page"],
                (next_leaf["title"] if next_leaf else None),
                (next_leaf["page"] if next_leaf else None),
            ))
        # executor.map pastra ordinea rezultatelor, deci bucla de mai jos
        # produce exact aceeasi iesire, fara cursa.
        chapter_results = [extract_chapter_content(cd) for cd in leaf_chapter_data]

        # Filtrăm capitolele goale
        for chapter in chapter_results:
            if len(chapter['content'].strip()) > 100:
                chapters.append(chapter)
                logger.info(f"  SALVAT: {chapter['title']} ({chapter['bookmark_pages']} pagini)")
            else:
                logger.info(f"  IGNORAT (prea scurt): {chapter['title']}")
        
        logger.info(f"=== FINAL: {len(chapters)} capitole ===")

        # Build tree labels for UI
        labels = []
        label_to_id = {}
        id_to_label = {}
        id_to_node = {n["id"]: n for n in tree_nodes}
        # build display labels with tree markers (no leading spaces)
        raw_labels = []
        def _label_prefix(level):
            if level <= 0:
                return ""
            return "|-- " * level
        for n in tree_nodes:
            raw_labels.append(f"{_label_prefix(n['level'])}{n['title']}")
        unique_labels = make_unique_titles(raw_labels)
        for n, lbl in zip(tree_nodes, unique_labels):
            labels.append(lbl)
            label_to_id[lbl] = n["id"]
            id_to_label[n["id"]] = lbl

        tree_info = {
            "nodes": tree_nodes,
            "id_map": id_to_node,
            "labels": labels,
            "label_to_id": label_to_id,
            "id_to_label": id_to_label,
            "leaf_ids": [n["id"] for n in leaf_nodes],
            "numbering_start_node_id": start_numbering_node_id
        }
        return chapters, tree_info
        
    except Exception as e:
        logger.error(f"Eroare la citire bookmarks.txt: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return []


# ----------------------------------------------------------------------
# extract_chapters_from_pdf
# ----------------------------------------------------------------------

def extract_chapters_from_pdf(pdf_path):
    """Extrage conținutul organizat pe capitole din PDF."""
    try:
        logger.info("=== ÎNCEPE PROCESARE FIȘIER ===")
        logger.info(f"Fișier PDF: {pdf_path}")
        
        reader = PdfReader(str(pdf_path))
        logger.info(f"PDF are {len(reader.pages)} pagini")
        
        
        
        # Verificăm dacă există bookmarks în PDF
        try:
            outlines = reader.outline
            logger.info(f"Bookmarks PDF: {'DA' if outlines else 'NU'}")
            if outlines:
                sample_titles = []
                for item in outlines[:3] if isinstance(outlines, list) else []:
                    if hasattr(item, 'title'):
                        sample_titles.append(item.title)
                logger.info(f"Bookmarks PDF (primele 3): {sample_titles}")
        except Exception as e:
            logger.info(f"Bookmarks PDF: EROARE la verificare - {e}")
            outlines = None
        
        # CAUTĂ bookmarks.txt în mai multe variante de nume
        pdf_stem = Path(pdf_path).stem
        # Generăm și varianta cu paranteze dacă lipsește
        variants = [
            pdf_stem,  # Varianta curentă
        ]
        
        # Dacă numele nu conține paranteze, încercăm și varianta cu paranteze
        if '(' not in pdf_stem and ')' not in pdf_stem:
            # Încercăm să recreăm varianta cu paranteze
            with_parentheses = pdf_stem.replace('ed.', '(ed.')
            if not with_parentheses.endswith(')'):
                with_parentheses += ')'
            variants.append(with_parentheses)
        
        bookmarks_paths = []
        for variant in variants:
            bookmarks_paths.extend([
                Path(pdf_path).with_suffix('.txt'),  # În același folder ca PDF
                DATA_PDFS_DIR / f"{variant}.txt",  # În data/pdfs
            ])
        
        # Eliminăm duplicatele și căile identice
        bookmarks_paths = list(dict.fromkeys(bookmarks_paths))  # Remove duplicates
        
        bookmarks_txt_path = None
        for path in bookmarks_paths:
            logger.debug(f"Verific bookmarks path: {path} - Există: {path.exists()}")
            if path.exists():
                bookmarks_txt_path = path
                logger.info(f"✅ Găsit bookmarks.txt la: {path}")
                break
            else:
                logger.info(f"❌ Căutat bookmarks.txt la: {path} - nu există")

        # Dacă nu găsim exact, încercăm matching normalizat în data/pdfs și uploads
        if not bookmarks_txt_path:
            try:
                target_norm = normalize_title_for_matching(Path(pdf_path).stem)
                search_dirs = [DATA_PDFS_DIR, Path(UPLOAD_FOLDER)]
                for d in search_dirs:
                    if not d.exists():
                        continue
                    for txt_file in d.glob("*.txt"):
                        stem_norm = normalize_title_for_matching(txt_file.stem)
                        if stem_norm == target_norm:
                            bookmarks_txt_path = txt_file
                            logger.info(f"✅ Găsit bookmarks (match normalizat): {txt_file}")
                            break
                    if bookmarks_txt_path:
                        break
            except Exception as e:
                logger.warning(f"Matching normalizat bookmarks eșuat: {e}")
        
        # ÎNCERCĂM bookmarks.txt dacă l-am găsit
        if bookmarks_txt_path:
            logger.info("=== ÎNCERCĂM BOOKMARKS.TXT ===")
            result = extract_from_bookmarks_file(bookmarks_txt_path, reader)
            if isinstance(result, tuple):
                chapters, tree_info = result
            else:
                chapters, tree_info = result, None
            logger.info(f"Rezultat bookmarks.txt: {len(chapters)} capitole")
            if tree_info:
                try:
                    pdf_name = Path(pdf_path).name
                    state.bookmarks_tree_cache[pdf_name] = tree_info
                except Exception:
                    pass
            if chapters:
                logger.info("✅ FOLOSIM BOOKMARKS.TXT")
                return chapters
            else:
                logger.info("⚠️ bookmarks.txt găsit dar fără capitole")
        
        # ÎNCERCĂM bookmarks PDF dacă există
        if outlines:
            logger.info("=== ÎNCERCĂM BOOKMARKS PDF ===")
            chapters = extract_from_pdf_bookmarks(reader)
            logger.info(f"Rezultat bookmarks PDF: {len(chapters)} capitole")
            if chapters:
                logger.info("✅ FOLOSIM BOOKMARKS PDF")
                return chapters
        
        # FALLBACK ULTIM: împărțire automată
        logger.info("=== FALLBACK: ÎMPĂRȚIRE AUTOMATĂ ===")
        chapters = extract_by_automatic_splitting(reader)
        logger.info(f"FALLBACK rezultat: {len(chapters)} capitole")
        return chapters
        
    except Exception as e:
        logger.error(f"Eroare la extragere capitole: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return []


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
