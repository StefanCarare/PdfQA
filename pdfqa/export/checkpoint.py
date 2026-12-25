"""Checkpoints: salvare si curatare a fisierelor temporare.

Procesarea poate dura zeci de minute, asa ca se salveaza periodic un
checkpoint. Daca utilizatorul opreste procesul, munca facuta nu se pierde.
La final, fisierele temporare se curata.
"""

import json
from datetime import datetime
from pathlib import Path

from pdfqa import state
from pdfqa.config.paths import UPLOAD_FOLDER
from pdfqa.core.logging_utils import live_log


# ----------------------------------------------------------------------
# save_manual_checkpoint
# ----------------------------------------------------------------------

def save_manual_checkpoint():

    if not state.current_filename:
        return "⚠️ Niciun fișier procesat încă."

    try:
        checkpoint_data = {
            'filename': state.current_filename,
            'book_summary': "🔁 Procesare întreruptă manual",
            'chapters': state.current_progress_chapters,
            'processed_date': datetime.now().isoformat(),
            'processing_level': state.current_level,
            'options': state.current_options,
            'manual_save': True
        }

        # Salvează doar ca fișier temporar
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_file = Path(UPLOAD_FOLDER) / f"{state.current_filename}_manual_save_{timestamp}.json"
        
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
        
        live_log(f"💾 Salvare manuală temporară: {temp_file}")

        # Actualizează și fișierele principale
        summary_file = Path(UPLOAD_FOLDER) / f"{state.current_filename}_summary.json"
        edited_file = Path(UPLOAD_FOLDER) / f"{state.current_filename}_edited.json"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
        with open(edited_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)

        # Șterge alte fișiere temporare
        cleanup_temporary_files(state.current_filename)

        return f"✅ Progres salvat manual în: {temp_file.name}"
    except Exception as e:
        return f"❌ Eroare la salvare: {e}"


# ----------------------------------------------------------------------
# cleanup_temporary_files
# ----------------------------------------------------------------------

def cleanup_temporary_files(original_filename):
    """Șterge fișierele temporare: checkpoint și manual_save."""
    try:
        # Șterge toate fișierele de tip _checkpoint_*.json
        checkpoint_files = Path(UPLOAD_FOLDER).glob(f"{original_filename}_checkpoint_*.json")
        for file in checkpoint_files:
            file.unlink()
            live_log(f"🗑️ Șters fișier temporar: {file.name}")

        # Șterge toate fișierele de tip _manual_save_*.json
        manual_files = Path(UPLOAD_FOLDER).glob(f"{original_filename}_manual_save_*.json")
        for file in manual_files:
            file.unlink()
            live_log(f"🗑️ Șters fișier temporar: {file.name}")

    except Exception as e:
        live_log(f"⚠️ Eroare la curățare fișiere temporare: {e}")
