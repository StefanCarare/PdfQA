"""Citirea si scrierea fisierelor JSON de rezumate.

Pe disc exista doua fisiere pentru fiecare carte: {carte}_summary.json cu
rezumatele generate si {carte}_edited.json cu versiunea editata de utilizator.
format_summary_from_json reconstruieste textul afisabil, cu numerotare
ierarhica si fara titlurile de front matter.
"""

import json
from datetime import datetime
from pathlib import Path

from pdfqa import state
from pdfqa.chapters.tree import _get_tree_info_for_filename
from pdfqa.config.paths import UPLOAD_FOLDER
from pdfqa.core.logging_utils import logger
from pdfqa.core.naming import (_is_front_matter_title, _starts_with_structural_number,
                               generate_hierarchical_number,
                               sanitize_bookmark_title_for_numbering)


# ----------------------------------------------------------------------
# save_edited_summary_to_json
# ----------------------------------------------------------------------

def save_edited_summary_to_json(edited_text, source_filename=None):
    """Salvează textul editat în fișierul JSON corespunzător."""
    try:
        if not edited_text or edited_text.strip() == "":
            return "⚠️ Nu există text de salvat."
        
        if not source_filename:
            return "⚠️ Nu ai selectat o carte pentru salvare."
        
        # Parsează textul editat în structură JSON (capitole + rezumat general)
        data = parse_edited_text_to_json(edited_text, source_filename)
        data['edited'] = True
        data['edit_date'] = datetime.now().isoformat()
        data['edited_by_user'] = True  # Marchează că e editat de utilizator
        
        # Salvează în fișierul JSON
        json_filename = f"{source_filename}_edited.json"
        json_path = Path(UPLOAD_FOLDER) / json_filename
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return f"✅ Modificări salvate în: {json_filename}"
        
    except Exception as e:
        logger.error(f"Eroare la salvare JSON: {e}")
        return f"❌ Eroare la salvare: {str(e)}"


# ----------------------------------------------------------------------
# parse_edited_text_to_json
# ----------------------------------------------------------------------

def parse_edited_text_to_json(edited_text, pdf_filename):
    """Parseaza textul editat intr-o structura JSON similara cu cea originala.

    Accepta ambele formate intalnite in productie:
      - cu marcatori:   "# REZUMATE PE CAPITOLE" / "## Titlu"
      - fara marcatori: "REZUMATE PE CAPITOLE"  / "Titlu"
    Seriaza care emite textul (format_summary_from_json) foloseste forma fara
    marcatori, iar fisierele salvate de versiuni vechi pot avea antetul
    "# REZUMAT EDITAT PENTRU:" cu iconita. Fara aceasta toleranta, parserul nu
    potrivi niciodata propriul output si tot textul cade in book_summary.
    """
    try:
        data = {
            'filename': pdf_filename,
            'book_summary': '',
            'chapters': [],
            'processed_date': datetime.now().isoformat(),
            'edited': True,
            'edit_date': datetime.now().isoformat()
        }

        # Parseaza textul editat (formatul generat de format_summary_from_json)
        lines = edited_text.strip().split('\n')
        current_section = 'general'
        current_content = []
        current_chapter_title = None
        in_chapters = False

        def _bare(header):
            """Linia de sectiune, cu sau fara '#' de la inceput."""
            return line.lstrip("#").strip().startswith(header)

        def _looks_like_chapter_title(idx):
            """Un titlu de capitol e scurt si nu se termina cu punctuatie de propozitie.

            Serializatorul scrie "titlu\\n\\nrezumat", iar rezumatul poate ocupa
            mai multe randuri - de aceea nu e suficient sa dam orice linie care
            nu se termina cu punct. Verificam si linia urmatoare: daca e lunga
            sau se termina cu punctuatie, e clar ca linia curenta e un titlu.
            """
            if len(line) > 120 or line[-1] in ".:!?;,":
                return False
            for nxt in lines[idx + 1:]:
                nxt = nxt.strip()
                if not nxt:
                    continue
                return len(nxt) > len(line) or nxt[-1] in ".:!?"
            return False

        for li, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line:
                continue

            # Ignoreaza antetul editat. Cautam marcajul in primele ~60 de caractere
            # ca sa acoperim toate variantele existente in productie:
            # "# REZUMAT EDITAT PENTRU:", "# 📝 REZUMAT EDITAT PENTRU:",
            # "􀀀 REZUMAT EDITAT PENTRU:".
            # Daca antetul ajunge in book_summary, format_summary_from_json intra
            # pe calea de "return direct" si pierde toate capitolele la randare.
            if "REZUMAT EDITAT PENTRU:" in line[:60]:
                continue

            if _bare("REZUMAT GENERAL"):
                current_section = 'general'
                current_content = []
                continue

            if _bare("REZUMATE PE CAPITOLE"):
                # Salvează rezumatul general acumulat
                if current_content:
                    data['book_summary'] = '\n'.join(current_content).strip()
                current_content = []
                in_chapters = True
                current_section = 'chapter'
                continue
            
            if in_chapters and (line.startswith("## ") or _looks_like_chapter_title(li)):
                # Salvează capitolul anterior
                if current_chapter_title and current_content:
                    data['chapters'].append({
                        'title': current_chapter_title,
                        'summary': '\n'.join(current_content).strip(),
                        'content': '',
                        'start_page': 0,
                        'end_page': 0
                    })
                # "## " se consuma doar daca exista; titlurile fara marcator se pastreaza cum sunt
                current_chapter_title = (line[3:].strip()
                                          if line.startswith("## ") else line.strip())
                current_content = []
                continue
            
            # Linii de conținut
            current_content.append(line)
        
        # Salvează ultimul capitol sau rezumatul general
        if in_chapters and current_chapter_title and current_content:
            data['chapters'].append({
                'title': current_chapter_title,
                'summary': '\n'.join(current_content).strip(),
                'content': '',
                'start_page': 0,
                'end_page': 0
            })
        elif current_section == 'general' and current_content and not data['book_summary']:
            data['book_summary'] = '\n'.join(current_content).strip()
        
        # Dacă nu s-au parsat corect, folosește tot textul ca rezumat general
        if not data['book_summary'] and not data['chapters']:
            data['book_summary'] = edited_text.strip()
        
        return data
        
    except Exception as e:
        logger.error(f"Eroare la parsare text: {e}")
        # Fallback: tot textul ca rezumat general
        return {
            'filename': pdf_filename,
            'book_summary': edited_text.strip(),
            'chapters': [],
            'processed_date': datetime.now().isoformat(),
            'edited': True,
            'edit_date': datetime.now().isoformat()
        }


# ----------------------------------------------------------------------
# create_initial_edited_version
# ----------------------------------------------------------------------

def create_initial_edited_version(original_data, filename):
    """Creează versiunea editată inițială din datele originale."""
    edited_data = {
        'filename': filename,
        'book_summary': original_data.get('book_summary', ''),
        'chapters': original_data.get('chapters', []),
        'hierarchy': original_data.get('hierarchy', []),
        'processed_date': original_data.get('processed_date', datetime.now().isoformat()),
        'edited': True,
        'edit_date': datetime.now().isoformat(),
        'edited_by_user': False  # Marchează că e copie automată
    }
    return edited_data


# ----------------------------------------------------------------------
# format_summary_from_json
# ----------------------------------------------------------------------

def format_summary_from_json(data, edited=False, filename=None):
    """Formatează rezumatele din JSON pentru afișare."""
    try:
        output = ""
        if edited:
            book_name = filename or data.get('filename', 'Carte necunoscută')
            output += f"􀀀 REZUMAT EDITAT PENTRU: {book_name}\n\n"
        else:
            output += "REZUMAT GENERAL AL CĂRȚII\n\n"
        
        # Rezumat general
        book_summary = data.get('book_summary', '').strip()
        if edited and book_summary:
            # Dacă textul salvat include deja antetele, îl curățăm și îl returnăm direct
            if "􀀀 REZUMAT EDITAT PENTRU:" in book_summary or "REZUMATE PE CAPITOLE" in book_summary:
                lines = book_summary.splitlines()
                cleaned = []
                seen_edit_header = False
                seen_chapter_header = False
                for line in lines:
                    if line.startswith("􀀀 REZUMAT EDITAT PENTRU:"):
                        if seen_edit_header:
                            continue
                        seen_edit_header = True
                    if line.startswith("REZUMATE PE CAPITOLE"):
                        if seen_chapter_header:
                            continue
                        seen_chapter_header = True
                    cleaned.append(line)
                return "\n".join(cleaned).strip()
        if book_summary:
            output += book_summary + "\n\n"
        
        # Rezumate pe capitole / ierarhie
        hierarchy = sorted(data.get('hierarchy', []), key=lambda n: n.get('id', 0))
        if hierarchy:
            output += "REZUMATE PE CAPITOLE\n\n"
            
            # Stack pentru numerotare ierarhică
            level_counters = [0]  # [capitol, subcapitol, subsubcapitol, ...]
            numbering_start_node_id = None
            numbering_started = not state.add_chapter_numbering

            if state.add_chapter_numbering:
                try:
                    file_key = filename or data.get('filename')
                    tree_info = _get_tree_info_for_filename(file_key) if file_key else None
                    if tree_info:
                        numbering_start_node_id = tree_info.get("numbering_start_node_id")
                except Exception:
                    numbering_start_node_id = None

                # Fallback automat: după front matter sau de la primul capitol numerotat structural
                if numbering_start_node_id is None:
                    root_nodes = [n for n in hierarchy if int(n.get('level', 0)) == 0]
                    first_structural = next(
                        (n for n in root_nodes if n.get('id') is not None and _starts_with_structural_number(n.get('title', ''))),
                        None
                    )
                    if first_structural is not None:
                        numbering_start_node_id = first_structural.get('id')
                    else:
                        first_non_front = next(
                            (n for n in root_nodes if n.get('id') is not None and not _is_front_matter_title(n.get('title', ''))),
                            None
                        )
                        if first_non_front is not None:
                            numbering_start_node_id = first_non_front.get('id')
                    if numbering_start_node_id is None and hierarchy:
                        numbering_start_node_id = hierarchy[0].get('id')
            
            for node in hierarchy:
                title = node.get('title', '')
                summary = (node.get('summary') or '').strip()
                level = int(node.get('level', 0))
                if title and summary:
                    display_title = sanitize_bookmark_title_for_numbering(title)
                    node_id = node.get('id')

                    if state.add_chapter_numbering and not numbering_started and node_id == numbering_start_node_id:
                        numbering_started = True
                        level_counters = [0]

                    # Numerotăm doar după punctul de start detectat/forțat
                    if state.add_chapter_numbering and numbering_started:
                        # Ajustăm stack-ul pentru nivelul curent
                        if level >= len(level_counters):
                            level_counters.extend([0] * (level - len(level_counters) + 1))
                        else:
                            level_counters = level_counters[:level+1]

                        # Incrementăm contorul pentru nivelul curent
                        level_counters[level] += 1

                        # Resetăm nivelurile inferioare
                        for i in range(level + 1, len(level_counters)):
                            level_counters[i] = 0

                        # Generăm numărul ierarhic
                        hierarchical_number = generate_hierarchical_number(level_counters[:level+1])
                        output += f"{hierarchical_number}. {display_title}\n\n"
                    else:
                        output += f"{title}\n\n"
                    output += summary + "\n\n"
        else:
            chapters = sorted(data.get('chapters', []), key=lambda c: c.get('node_id', c.get('id', 0)))
            if chapters:
                output += "REZUMATE PE CAPITOLE\n\n"
                
                # Numerotare pentru capitole principale (nivel 1)
                chapter_counter = 0
                start_index = 0

                if state.add_chapter_numbering:
                    structural_idx = next(
                        (idx for idx, chapter in enumerate(chapters) if _starts_with_structural_number(chapter.get('title', ''))),
                        None
                    )
                    if structural_idx is not None:
                        start_index = structural_idx
                    else:
                        non_front_idx = next(
                            (idx for idx, chapter in enumerate(chapters) if not _is_front_matter_title(chapter.get('title', ''))),
                            0
                        )
                        start_index = non_front_idx
                
                for i, chapter in enumerate(chapters, 1):
                    title = chapter.get('title', f'Capitol {i}')
                    display_title = sanitize_bookmark_title_for_numbering(title)
                    should_number = state.add_chapter_numbering and i - 1 >= start_index
                    if should_number:
                        chapter_counter += 1
                    
                    # Adăugăm capitolul cu/sau fără numerotare
                    # global add_chapter_numbering
                    if should_number:
                        output += f"{chapter_counter}. {display_title}\n\n"
                    else:
                        output += f"{title}\n\n"
                    
                    summary = chapter.get('summary', '').strip()
                    if summary:
                        # Pentru conținutul capitolului, nu aplicăm numerotare suplimentară
                        output += summary + "\n\n"
        
        return output.strip()
    except Exception as e:
        logger.error(f"Eroare la formatare JSON: {e}")
        return f"❌ Eroare la formatare: {str(e)}"
