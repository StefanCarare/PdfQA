"""Ordonarea capitolelor dupa bookmark-urile PDF-ului.

Cand fisierul .txt de bookmark-uri lipseste sau e inconsistent, titlurile se
potpotentia cu ordinea reala din outline-ul PDF-ului, pentru ca rezumatele sa
urmeze ordinea de citire a cartii.
"""
import re
from pathlib import Path

from pdfqa.config.paths import DATA_PDFS_DIR, UPLOAD_FOLDER
from pdfqa.core.logging_utils import logger
from pdfqa.core.text_utils import normalize_title_for_matching



# ----------------------------------------------------------------------
# get_bookmark_order
# ----------------------------------------------------------------------

def get_bookmark_order(filename):
    """
    Obține ordinea capitolelor din bookmarks pentru păstrarea ordinii corecte.
    """
    try:
        logger.info(f"=== EXTRAGERE ORDINE BOOKMARKS pentru: {filename} ===")
        
        # Căi posibile pentru bookmarks.txt
        pdf_path = Path(UPLOAD_FOLDER) / filename
        pdf_stem = pdf_path.stem
        
        # Generăm variante de nume posibile
        variants = [pdf_stem]  # Varianta exactă
        
        # Dacă numele conține "ed.", încercăm și varianta cu "(ed."
        if 'ed.' in pdf_stem and '(' not in pdf_stem:
            with_parentheses = pdf_stem.replace('ed.', '(ed.')
            if not with_parentheses.endswith(')'):
                with_parentheses += ')'
            variants.append(with_parentheses)
        
        # Dacă numele conține "(ed.", încercăm și varianta cu "ed."
        if '(ed.' in pdf_stem:
            without_parentheses = pdf_stem.replace('(ed.', 'ed.').rstrip(')')
            variants.append(without_parentheses)
        
        logger.info(f"Variante de nume căutate: {variants}")
        
        # Căi posibile pentru bookmarks (match exact)
        bookmarks_paths = []
        for variant in variants:
            bookmarks_paths.extend([
                DATA_PDFS_DIR / f"{variant}.txt",
                Path(UPLOAD_FOLDER) / f"{variant}.txt",
                pdf_path.with_name(f"{variant}.txt")
            ])
        
        # Eliminăm duplicatele
        bookmarks_paths = list(dict.fromkeys(bookmarks_paths))
        
        # Căutăm bookmarks.txt (match exact)
        bookmarks_file = None
        for path in bookmarks_paths:
            logger.debug(f"Verificăm: {path} - există: {path.exists()}")
            if path.exists():
                bookmarks_file = path
                logger.info(f"✅ Găsit bookmarks: {path}")
                break

        # Dacă nu găsim, încercăm matching normalizat în data/pdfs și uploads
        if not bookmarks_file:
            try:
                target_norm = normalize_title_for_matching(Path(filename).stem)
                search_dirs = [DATA_PDFS_DIR, Path(UPLOAD_FOLDER)]
                for d in search_dirs:
                    if not d.exists():
                        continue
                    for txt_file in d.glob("*.txt"):
                        stem_norm = normalize_title_for_matching(txt_file.stem)
                        if stem_norm == target_norm:
                            bookmarks_file = txt_file
                            logger.info(f"✅ Găsit bookmarks (match normalizat): {txt_file}")
                            break
                    if bookmarks_file:
                        break
            except Exception as e:
                logger.warning(f"Matching normalizat bookmarks eșuat: {e}")
        
        if not bookmarks_file:
            logger.warning(f"❌ Nu s-a găsit bookmarks.txt pentru {filename}")
            logger.warning(f"   Căutat în: {[str(p) for p in bookmarks_paths]}")
            
            # Listăm fișierele din data/pdfs pentru debugging
            pdfs_folder = DATA_PDFS_DIR
            if pdfs_folder.exists():
                txt_files = [f.name for f in pdfs_folder.iterdir() if f.suffix == '.txt']
                logger.info(f"Fișiere .txt în data/pdfs: {txt_files}")
            return None
            
        # Citim bookmarks și extragem ordinea (cu duplicate păstrate)
        order_list = []
        order_map = {}
        originals_map = {}
        with open(bookmarks_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        logger.info(f"Linii bookmarks citite: {len(lines)}")
        
        for index, line in enumerate(lines):
            # Ignorăm markerii operaționali
            line = re.sub(r'<\s*start-nb\s*>', '', line, flags=re.IGNORECASE).strip()
            if re.fullmatch(r'<\s*(stop|sfarsit)\s*>', line, flags=re.IGNORECASE):
                continue
            if not line:
                continue
            title = None
            # Încercăm mai multe formate de separare
            if '\t' in line:
                title = line.split('\t')[0].strip()
            elif ',' in line and line.count(',') == 1:
                parts = line.split(',')
                if len(parts) == 2 and parts[1].strip().isdigit():
                    title = parts[0].strip()
                else:
                    title = line.strip()
            elif ' ' in line and line.split()[-1].isdigit():
                # Ultimul cuvânt e numărul paginii
                parts = line.split()
                title = ' '.join(parts[:-1]).strip()
            else:
                # Presupunem că întreaga linie e titlul
                title = line.strip()
            
            if title and len(title) >= 1:  # Permite titluri scurte (ex: Pi, e)
                normalized_title = normalize_title_for_matching(title)
                order_list.append(normalized_title)
                order_map.setdefault(normalized_title, []).append(index)
                originals_map.setdefault(normalized_title, []).append(title)
                logger.debug(f"Bookmark [{index}]: '{title}' -> '{normalized_title}'")
        
        logger.info(f"Capitole bookmarks extrase: {len(order_list)} (unique: {len(order_map)})")
        return {
            "order_list": order_list,
            "order_map": order_map,
            "originals_map": originals_map
        }
    except Exception as e:
        logger.error(f"Eroare la obținere ordine bookmarks: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None


# ----------------------------------------------------------------------
# order_chapters_by_bookmarks
# ----------------------------------------------------------------------

def order_chapters_by_bookmarks(chapters, bookmark_info):
    """Ordonează capitolele după bookmarks, păstrând duplicatele corect."""
    if not bookmark_info or not chapters:
        return chapters
    order_list = bookmark_info.get("order_list") if isinstance(bookmark_info, dict) else None
    if not order_list:
        return chapters
    
    # Map titlu normalizat -> listă indici capitole (în ordinea lor curentă)
    norm_to_indices = {}
    for idx, ch in enumerate(chapters):
        norm = normalize_title_for_matching(ch.get('title', ''))
        norm_to_indices.setdefault(norm, []).append(idx)
    
    used_indices = set()
    ordered = []
    
    # 1) potriviri exacte, în ordinea bookmarks (cu duplicate)
    for norm_title in order_list:
        candidates = norm_to_indices.get(norm_title, [])
        if candidates:
            # găsim primul nefolosit
            pick = None
            while candidates:
                cand = candidates.pop(0)
                if cand not in used_indices:
                    pick = cand
                    break
            if pick is not None:
                used_indices.add(pick)
                ordered.append(chapters[pick])
                continue
    
    # 2) potriviri parțiale pentru capitole rămase
    remaining_indices = [i for i in range(len(chapters)) if i not in used_indices]
    for norm_title in order_list:
        # dacă există exact match, nu mai căutăm parțial
        if norm_title in norm_to_indices:
            continue
        best_idx = None
        best_diff = None
        for i in remaining_indices:
            ch_norm = normalize_title_for_matching(chapters[i].get('title', ''))
            if ch_norm and (norm_title in ch_norm or ch_norm in norm_title):
                diff = abs(len(norm_title) - len(ch_norm))
                if best_idx is None or diff < best_diff:
                    best_idx = i
                    best_diff = diff
        if best_idx is not None:
            used_indices.add(best_idx)
            ordered.append(chapters[best_idx])
            remaining_indices = [i for i in remaining_indices if i != best_idx]
    
    # 3) restul în ordinea inițială
    for i in range(len(chapters)):
        if i not in used_indices:
            ordered.append(chapters[i])
    return ordered


# ----------------------------------------------------------------------
# merge_chapters_intelligently
# ----------------------------------------------------------------------

def merge_chapters_intelligently(existing_chapters, new_chapters, bookmark_order=None):
    """
    Unește capitolele inteligent: actualizează capitolele existente cu cele noi,
    păstrează capitolele vechi care nu sunt în noile capitole, evită duplicările.
    """
    logger.info("=== MERGE CHAPTERS INTELLIGENTLY ===")
    logger.info(f"Capitole existente: {len(existing_chapters)}")
    logger.info(f"Capitole noi: {len(new_chapters)}")

    def summary_quality(summary_text):
        """
        Scor simplu de calitate pentru rezumat:
        0 = gol, 1 = placeholder/generic, 2 = foarte scurt, 3 = rezumat util.
        """
        text = (summary_text or "").strip()
        if not text:
            return 0

        lower_text = text.lower()
        placeholder_markers = [
            "dezactivat",
            "neprocesat",
            "nu s-au putut genera",
        ]

        if text.startswith("⏭️") or any(marker in lower_text for marker in placeholder_markers):
            return 1
        if len(text) < 40:
            return 2
        return 3
    
    def _norm_title(title):
        return normalize_title_for_matching(title or "")

    # Creăm un dicționar cu capitolele noi pentru căutare rapidă (cheie normalizată)
    new_chapters_dict = {}
    for chapter in new_chapters:
        key = _norm_title(chapter.get('title', ''))
        if not key:
            key = chapter.get('title', '')
        # Dacă există deja, păstrăm varianta cu rezumat mai lung
        if key in new_chapters_dict:
            prev = new_chapters_dict[key]
            prev_len = len((prev.get('summary') or "").strip())
            cur_len = len((chapter.get('summary') or "").strip())
            if cur_len >= prev_len:
                new_chapters_dict[key] = chapter
        else:
            new_chapters_dict[key] = chapter
    
    # Lista finală de capitole
    final_chapters = []
    
    # PAS 1: Actualizăm capitolele existente cu cele noi
    for existing_chapter in existing_chapters:
        title = existing_chapter.get('title', '')
        key = _norm_title(title)
        if key in new_chapters_dict:
            new_chapter = new_chapters_dict[key]
            existing_summary = existing_chapter.get('summary', '')
            new_summary = new_chapter.get('summary', '')

            # Daca noul capitol are timeout, il pastram ca atare (nu pastram rezumat vechi)
            if new_chapter.get('timeout_exceeded'):
                final_chapters.append(new_chapter)
                logger.info(f"  TIMEOUT: {title} (fortam pastrarea timeout-ului)")
                del new_chapters_dict[title]
                continue

            existing_quality = summary_quality(existing_summary)
            new_quality = summary_quality(new_summary)

            # Nu degradam continutul: pastram capitolul existent daca noul rezumat
            # este generic/placeholder sau mai slab decat ce avem deja.
            if new_quality > existing_quality:
                final_chapters.append(new_chapter)
                logger.info(f"  ACTUALIZAT: {title} (calitate noua {new_quality} > veche {existing_quality})")
            elif new_quality == existing_quality and new_quality >= 3 and len((new_summary or "").strip()) >= len((existing_summary or "").strip()):
                final_chapters.append(new_chapter)
                logger.info(f"  ACTUALIZAT: {title} (calitate egala, rezumat nou mai complet)")
            else:
                final_chapters.append(existing_chapter)
                logger.info(f"  PASTRAT EXISTENT: {title} (evitam inlocuire cu rezumat mai slab/generic)")

            # Marcăm ca folosit
            del new_chapters_dict[key]
        else:
            # Păstrăm capitolul existent nemodificat
            final_chapters.append(existing_chapter)
            logger.info(f"  PĂSTRAT: {title}")
    
    # PAS 2: Adăugăm capitolele noi care nu existau
    existing_norms = {_norm_title(ch.get('title', '')) for ch in final_chapters}
    for new_chapter in new_chapters_dict.values():
        new_key = _norm_title(new_chapter.get('title', ''))
        if new_key in existing_norms:
            continue
        final_chapters.append(new_chapter)
        existing_norms.add(new_key)
        logger.info(f"  ADĂUGAT NOU: {new_chapter.get('title', '')}")
    
    # PAS 3: Sortăm după bookmarks dacă avem
    if bookmark_order is not None:
        final_chapters = order_chapters_by_bookmarks(final_chapters, bookmark_order)
        logger.info("Capitole sortate după bookmarks (cu duplicate)")
    
    logger.info(f"Total capitole final: {len(final_chapters)}")
    return final_chapters
