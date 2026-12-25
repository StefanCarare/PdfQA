"""Cautare exacta de termen in cartea procesata (full-text search)."""

import json
import os
import os
import re
import urllib.parse
from pdfqa.llm.vectorstore import _normalize_display_text
import unicodedata
import pymupdf as fitz

from pathlib import Path

from pdfqa.config.paths import UPLOAD_FOLDER
from pdfqa.core.logging_utils import logger


def _normalize(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower()


def _split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _exact_pages(pdf_path, term_norm, start_page, end_page):
    """Returneaza lista de pagini (1-indexed) din interval care contin termenul."""
    if not start_page:
        return []
    end = end_page or start_page
    pages = []
    try:
        doc = fitz.open(str(pdf_path))
        for pno in range(start_page - 1, end):
            if pno < 0 or pno >= len(doc):
                continue
            text = doc[pno].get_text()
            if term_norm in _normalize(text):
                pages.append(pno + 1)
        doc.close()
    except Exception as e:
        logger.warning("Eroare la citirea PDF pentru pagini exacte: %s" % e)
    return pages


def _find_summary_file(filename):
    stem = Path(filename).stem
    candidates = [
        Path(UPLOAD_FOLDER).parent / "data" / "processed" / (stem + ".pdf_summary.json"),
        Path(UPLOAD_FOLDER).parent.parent / "pdfqa" / "data" / "processed" / (stem + ".pdf_summary.json"),
    ]
    for c in candidates:
        if c.exists():
            return c
    for c in Path(".").rglob(stem + ".pdf_summary.json"):
        return c
    return None


def search_term_in_book(term, filename, context_sentences=2, whole_word=False, pdf_link=False, group_distance=3):
    if not term or not term.strip():
        return "Introdu un termen de cautat."

    summary_file = _find_summary_file(filename)
    if summary_file is None:
        return "Nu s-a gasit fisierul procesat pentru '%s'." % filename

    try:
        with open(summary_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.error("Eroare la citirea rezumatului: %s" % e)
        return "Eroare la citirea fisierului: %s" % e

    chapters = data.get("chapters", [])
    if not chapters:
        return "Cartea nu are capitole procesate."

    # elimină titlurile de capitole din conținut (header-e inline), insensibil la diacritice
    all_titles = [ (ch.get("title") or "").strip() for ch in chapters ]
    _variants = {
        'a': 'aăâ', 'A': 'AĂÂ',
        'i': 'iî', 'I': 'IÎ',
        's': 'sș', 'S': 'SȘ',
        't': 'tț', 'T': 'TȚ',
    }
    def _title_pattern(t):
        out = []
        for ch in t:
            if ch in _variants:
                out.append('[' + ''.join(re.escape(c) for c in _variants[ch]) + ']')
            else:
                out.append(re.escape(ch))
        return ''.join(out)
    def _strip_titles(text):
        for t in all_titles:
            if t:
                text = re.sub(_title_pattern(t), "", text, flags=re.IGNORECASE)
        return text

    term_norm = _normalize(term)
    total = 0
    lines = []
    mode = " (cuvant intreg)" if whole_word else ""
    lines.append("Termen cautat: \"%s\"%s" % (term, mode))
    lines.append("Carte: %s" % data.get("filename", filename))
    lines.append("")

    if whole_word:
        whole_re = re.compile(r"(?<![a-z0-9])" + re.escape(term_norm) + r"(?![a-z0-9])")

    pdf_path = Path(UPLOAD_FOLDER) / filename


    for ch in chapters:
        title = ch.get("title", "Fara titlu")
        content = ch.get("content", "") or ""
        content = _strip_titles(content)
        content = re.sub(r"[A-ZĂÂÎȘȚ\-,]{3,}(?:\s+[A-ZĂÂÎȘȚ\-,]{3,})+", "", content)
        content = re.sub(r"\d{1,4}\s+[A-ZĂÂÎȘȚ\-]{3,}(?:\s+[A-ZĂÂÎȘȚ\-]{3,})*", "", content)
        content = re.sub(r"[A-ZĂÂÎȘȚ\-,]{3,}(?:\s+[A-ZĂÂÎȘȚ\-,]{3,})*\s+\d{1,4}", "", content)
        start_page = ch.get("start_page")
        end_page = ch.get("end_page")
        page_info = ""
        if start_page and end_page:
            page_info = "p. %s-%s" % (start_page, end_page)
        elif start_page:
            page_info = "p. %s" % start_page

        sentences = _split_sentences(content)
        hits = []
        last_hit_word_idx = -10**9
        word_cursor = 0
        for i, sent in enumerate(sentences):
            sent_words = len(sent.split())
            sent_norm = _normalize(sent)
            if whole_word:
                if not whole_re.search(sent_norm):
                    word_cursor += sent_words
                    continue
            else:
                if term_norm not in sent_norm:
                    word_cursor += sent_words
                    continue
            # Grupare aparitii apropiate (sub group_distance cuvinte distanta) -> o singura aparitie
            if word_cursor - last_hit_word_idx <= group_distance:
                word_cursor += sent_words
                continue
            last_hit_word_idx = word_cursor
            word_cursor += sent_words
            ctx_start = max(0, i - 2)
            ctx_end = min(len(sentences), i + 3)
            ctx = " ".join(sentences[ctx_start:ctx_end])
            ctx = re.sub(r"\s+", " ", ctx).strip()
            hits.append(ctx)

        if not hits:
            continue

        total += len(hits)
        header = "<span style=\"font-size:1.25em;font-weight:bold\">%s</span>" % title
        if page_info:
            header += " - %s" % page_info
        exact_pages = _exact_pages(pdf_path, term_norm, start_page, end_page) if pdf_link else []
        lines.append(header)
        seen_ctx = set()
        prev_page_idx = 0
        for idx, ctx in enumerate(hits, 1):
            norm_ctx = _normalize_display_text(ctx)
            if norm_ctx in seen_ctx:
                continue
            seen_ctx.add(norm_ctx)
            highlighted = re.sub(re.escape(term), lambda m: "**%s**" % m.group(0), ctx, flags=re.IGNORECASE)
            line = "  %d. %s" % (idx, highlighted)
            if pdf_link:
                # Alege pagina exacta (secvential din paginile care contin termenul)
                if exact_pages:
                    if prev_page_idx < len(exact_pages):
                        page = exact_pages[prev_page_idx]
                        prev_page_idx += 1
                    else:
                        page = exact_pages[-1]
                else:
                    page = start_page
                if page:
                    line += "  [p.%d]" % page
            lines.append(line)
            lines.append("")
        lines.append("")
    lines.insert(2, "Total aparitii: %d" % total)
    return "\n".join(lines)


    if total == 0:
        return "Termenul \"%s\" nu a fost gasit in carte." % term


def open_pdf_at_first_page(book, term, whole_word=False):
    import webbrowser
    pdf_path = None
    import glob
    for root, _, files in os.walk('.'):
        for f in files:
            if f == book or f.startswith(book.split('.')[0]) and f.endswith('.pdf'):
                pdf_path = os.path.join(root, f)
                break
        if pdf_path:
            break
    if not pdf_path or not os.path.exists(pdf_path):
        return "PDF negasit"
    pages = []
    try:
        import pymupdf as fitz
        doc = fitz.open(pdf_path)
        term_l = term.lower()
        for i in range(len(doc)):
            if term_l in doc[i].get_text().lower():
                pages.append(i+1)
                break
        doc.close()
    except Exception:
        pass
    page = pages[0] if pages else 1
    url = "file:///" + os.path.abspath(pdf_path).replace("\\", "/") + "#page=" + str(page)
    webbrowser.open(url)
    return "Deschis la p.%d" % page
