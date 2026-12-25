"""Exportul in CSV: istoricul intrebarilor si rezumatele editate."""
import csv
from datetime import datetime
from pathlib import Path

from pdfqa.config.paths import EXPORTS_FOLDER, QA_HISTORY_CSV
from pdfqa.core.logging_utils import logger


# ----------------------------------------------------------------------
# save_to_csv
# ----------------------------------------------------------------------

def save_to_csv(question, answer):
    """Adauga o intrebare/raspuns in istoricul CSV.

    Calea vine din config.paths, nu din directorul de lucru curent - altfel
    istoricul s-ar scrie in folderul din care ai pornit aplicatia.
    """
    history_file = Path(QA_HISTORY_CSV)
    history_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = history_file.exists()
    with open(history_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Întrebare", "Răspuns"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([timestamp, question, answer])


# ----------------------------------------------------------------------
# export_edited_summary_to_csv
# ----------------------------------------------------------------------

def export_edited_summary_to_csv(edited_text):
    """Exportă textul editat în CSV."""
    try:
        if not edited_text or edited_text.strip() == "":
            return "⚠️ Nu există text de exportat."
        
        export_dir = Path(EXPORTS_FOLDER)
        export_dir.mkdir(parents=True, exist_ok=True)
        
        # Deducem titlul din antet dacă există
        first_line = edited_text.strip().splitlines()[0] if edited_text.strip() else ""
        title = "Rezumat"
            
        # Verificăm formatul nou
        if first_line.startswith("􀀀 REZUMAT EDITAT PENTRU:"):
            title = first_line.replace("􀀀 REZUMAT EDITAT PENTRU:", "").strip()
        # Verificăm și formatul vechi
        elif first_line.startswith("# 📝 REZUMAT EDITAT PENTRU:"):
            title = first_line.replace("# 📝 REZUMAT EDITAT PENTRU:", "").strip()
            
        import re
        title = title.replace(".pdf", "").strip()
        title = re.sub(r"\s+ed\.\s+.*$", "", title, flags=re.IGNORECASE).strip()
        timestamp = datetime.now().strftime("%Y-%m-%d %H%M")
        safe_title = re.sub(r'[\\/*?:"<>|]', '-', title).strip()
        
        # Asigurăm că titlul nu este gol
        if not safe_title or safe_title == "Rezumat":
            safe_title = "Rezumat_Nedenumit"        
        
        csv_filename = str(export_dir / f"Rezumat - {safe_title} - {timestamp}.csv")
        
        import csv
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Tip", "Data Export", "Continut"])
            writer.writerow([
                "Rezumat Editat", 
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                edited_text
            ])
        
        return f"✅ Exportat în: {csv_filename}"
        
    except Exception as e:
        logger.error(f"Eroare la export CSV editat: {e}")
        return f"❌ Eroare: {str(e)}"
