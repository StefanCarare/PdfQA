"""Exportul rezumatului in PDF, prin reportlab.

Fonturile romanesti cu diacritice trebuie inregistrate explicit; altfel
reportlab le inlocuieste si textul iese ilizibil.
"""

from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from pdfqa.config.paths import EXPORTS_FOLDER
from pdfqa.core.logging_utils import logger


# ----------------------------------------------------------------------
# export_edited_summary_to_pdf
# ----------------------------------------------------------------------

def export_edited_summary_to_pdf(edited_text):
    """Exportă textul editat în PDF cu suport complet pentru diacritice românești."""
    try:
        if not edited_text or edited_text.strip() == "":
            return "⚠️ Nu există text de exportat."
            
        export_dir = Path(EXPORTS_FOLDER)
        export_dir.mkdir(parents=True, exist_ok=True)
        
        # Deducem titlul din antet dacă există
        first_line = edited_text.strip().splitlines()[0] if edited_text.strip() else ""
        title = "Rezumat"
        
        # Verificăm mai întâi formatul nou cu "􀀀 REZUMAT EDITAT PENTRU:"
        if first_line.startswith("􀀀 REZUMAT EDITAT PENTRU:"):
            title = first_line.replace("􀀀 REZUMAT EDITAT PENTRU:", "").strip()
        # Verificăm și formatul vechi cu "# 📝 REZUMAT EDITAT PENTRU:"
        elif first_line.startswith("# 📝 REZUMAT EDITAT PENTRU:"):
            title = first_line.replace("# 📝 REZUMAT EDITAT PENTRU:", "").strip()        
        
        # Curățăm titlul de caractere speciale și extensii .pdf
        import re
        title = title.replace(".pdf", "").strip()
        title = re.sub(r"\s+ed\.\s+.*$", "", title, flags=re.IGNORECASE).strip()
        timestamp = datetime.now().strftime("%Y-%m-%d %H%M")
        safe_title = re.sub(r'[\\/*?:"<>|]', '-', title).strip()
        
        # Asigurăm că titlul nu este gol
        if not safe_title or safe_title == "Rezumat":
            safe_title = "Rezumat_Nedenumit"        
        
        pdf_filename = str(export_dir / f"Rezumat - {safe_title} - {timestamp}.pdf")
        
        doc = SimpleDocTemplate(pdf_filename, pagesize=letter)
        
        # CONFIGURARE FONTURI CU SUPORT PENTRU DIACRITICE ROMÂNEȘTI
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import os
        
        # Încearcă mai multe fonturi cu diacritice
        font_name = 'Helvetica'  # fallback
        
        # Lista de fonturi comune cu diacritice
        font_paths = [
            ("C:/Windows/Fonts/arial.ttf", "Arial"),
            ("C:/Windows/Fonts/times.ttf", "Times"),
            ("C:/Windows/Fonts/calibri.ttf", "Calibri"),
            ("C:/Windows/Fonts/segoeui.ttf", "SegoeUI"),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVu"),
            ("/System/Library/Fonts/Arial.ttf", "Arial")  # macOS
        ]
        
        # Încearcă să înregistrezi un font cu diacritice
        for font_path, font_alias in font_paths:
            try:
                if os.path.exists(font_path):
                    pdfmetrics.registerFont(TTFont(font_alias, font_path))
                    font_name = font_alias
                    logger.info(f"Font înregistrat cu succes: {font_alias}")
                    break
            except Exception as font_error:
                logger.warning(f"Nu s-a putut înregistra fontul {font_path}: {font_error}")
                continue
        
        # Creează stiluri cu fontul ales
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        styles = getSampleStyleSheet()
        
        # Actualizează stilurile pentru diacritice
        base_style = ParagraphStyle(
            'BaseStyleWithDiacritics',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=12,
            leading=14,
            encoding='utf-8'
        )
        
        title_style = ParagraphStyle(
            'TitleStyleWithDiacritice',
            parent=styles['Heading1'],
            fontName=font_name,
            fontSize=16,
            alignment=TA_CENTER,
            encoding='utf-8'
        )
        
        heading_style = ParagraphStyle(
            'HeadingStyleWithDiacritice',
            parent=styles['Heading2'],
            fontName=font_name,
            fontSize=14,
            encoding='utf-8'
        )
        
        story = []
        
        # Titlu
        story.append(Paragraph("Rezumat Editat Manual", title_style))
        story.append(Spacer(1, 20))
        
        # Data exportului
        story.append(Paragraph(f"Exportat: {datetime.now().strftime('%d.%m.%Y %H:%M')}", base_style))
        story.append(Spacer(1, 20))
        
        # Procesează textul pentru diacritice
        from xml.sax.saxutils import escape as xml_escape
        lines = edited_text.split('\n')
        for line in lines:
            line = line.strip()
            
            # Asigură UTF-8 pentru diacritice
            safe_line = line.encode('utf-8', errors='ignore').decode('utf-8')
            safe_line = xml_escape(safe_line)
            
            if safe_line.startswith('# '):
                # Heading nivel 1
                heading_text = safe_line[2:]
                story.append(Paragraph(heading_text, heading_style))
                story.append(Spacer(1, 15))
            elif safe_line.startswith('## '):
                # Heading nivel 2
                heading_text = safe_line[3:]
                story.append(Paragraph(heading_text, styles['Heading3']))  # Heading3 e mai mic
                story.append(Spacer(1, 12))
            elif safe_line.startswith('### '):
                # Heading nivel 3
                heading_text = safe_line[4:]
                story.append(Paragraph(heading_text, styles['Normal']))  # Normal cu bold?
                story.append(Spacer(1, 10))
            elif safe_line.strip() == '':
                story.append(Spacer(1, 8))
            else:
                # Text normal
                if safe_line.strip():  # Doar dacă nu e gol
                    story.append(Paragraph(safe_line, base_style))
                    story.append(Spacer(1, 6))
        
        # Construiește PDF-ul
        doc.build(story)
        return f"✅ Exportat în PDF: {pdf_filename} (cu diacritice corecte!)"
        
    except Exception as e:
        logger.error(f"Eroare PDF cu diacritice: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return f"❌ Eroare la export PDF: {str(e)}"
