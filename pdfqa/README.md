# PDF QA Assistant

Aplicatie Gradio care citeste un PDF, detecteaza capitolele din bookmark-uri,
genereaza rezumate per capitol cu **Ollama** (in paralel, cu timeout si reluare),
aplica o critica anti-halucinatii, produce un rezumat general al cartii si permite
exportul in PDF/CSV si intrebari pe baza vectorstore-ului.

> **Nota:** OCR-ul este instalat si configurat, dar neconectat in cod — vezi
> sectiunea 6. Functioneaza pe PDF-uri cu text real.

---

## 1. Cerinte de sistem

| Componenta | Rol | Verificare |
|---|---|---|
| **Python 3.10 – 3.12** | runtime | `python --version` |
| **Ollama** | LLM local | `ollama serve` + `ollama pull mistral:latest`, `ollama pull qwen2.5:3b` |
| **Tesseract OCR** | OCR pe pagini scanate (neconectat, vezi 6) | `C:\Program Files\Tesseract-OCR\tesseract.exe` |
| **Poppler** | `pdf2image` (pagini -> PNG) | `C:\poppler-25.12.0\Library\bin` |

Ultimele doua au valori implicite, dar pot fi suprapuse prin variabilele de
mediu `TESSERACT_PATH` si `POPPLER_PATH` (fara a modifica codul).

## 2. Instalare de la zero

Structura proiectului este gandita ca **sursa sa fie suficienta**: copiati
folderul `pdfqa/` intr-un loc nou, dati cu `install.bat`, si ati rulat.

Dublu-clic pe **`install.bat`**. El:

1. verifica ca Python exista in `PATH`
2. creeaza mediul virtual `.venv`
3. actualizeaza `pip`
4. instaleaza `pdfqa\requirements.txt` (5–15 minute; `torch` este mare)

Apoi porneste cu **`run_gradio_tab.bat`**.

### Instalare manuala

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -r pdfqa\requirements.txt
```

### torch cu CUDA

`requirements.txt` cere `torch` simplu (CPU). Pentru GPU:

```bat
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

## 3. Pornire

Dublu-clic pe **`run_gradio_tab.bat`**, sau manual:

```bat
.venv\Scripts\python -m pdfqa.app
```

Se deschide automat la <http://127.0.0.1:7860>. Adresa exacta si toate caile
folosite se afiseaza in consola, la pornire.

### Variabile de pornire

| Variabila | Implicit | Descriere |
|---|---|---|
| `GRADIO_PORT` | `7860` | portul serverului local |
| `GRADIO_SHARE` | `0` | `1` = tunel public `gradio.live` ( cere internet + `frpc` ) |

Tunelul public este **oprit implicit**: nu adauga nimai pentru utilizare locala,
si cand helperul `frpc` lipseste, browserul ramane pe un URL inaccesibil si
afiseaza *„Connection errored out"*. Pentru acces de pe alt dispozitiv:

```bat
set GRADIO_SHARE=1
python qa_gradio_app.py
```

## 4. Structura proiectului

Punctul de intrare a ramas `qa_gradio_app.py`; logica e in pachetul `pdfqa/`.

```
PdfQA\                         ← container: .venv, install.bat, run_gradio_tab.bat
└─ pdfqa\                      ← RĂDĂCINA PROIECTULUI (tot ce trebuie copiat)
   ├─ app.py                   punct de intrare / orchestrator (~1100 linii)
   ├─ config/                  cai si constante  ← SINGLE punct de decizie
   ├─ core/                    logging, utilitare text, limba, denumiri
   ├─ prompts/                 template-uri + presets_builtin.yaml / presets_custom.json
   ├─ pdf/                     extragerea textului si a capitolelor
   ├─ chapters/                arbore de capitole, ordonare
   ├─ llm/                     sumarizare, vectorstore
   ├─ library/                 modul Python: bibliotecile de carti
   ├─ export/                  JSON, PDF, CSV, checkpoint-uri
   ├─ pipeline/                fazele procesarii (4 workeri, indexare)
   ├─ ui/                      cate un modul pentru fiecare tab Gradio
   ├─ requirements.txt         dependente
   ├─ Modelfile                configuratie model Ollama (num_gpu / num_thread)
   └─ README.md
```

Pornirea este `python -m pdfqa.app` din directorul container, deci importurile
`from pdfqa.config.paths import ...` raman neschimbate.

### Date create la runtime

| Cale | Rol | Continut |
|---|---|---|
| `pdfqa/data/library/` | **intrare** | cartile tale neprocesate: `.pdf` + `.txt` de bookmark-uri |
| `pdfqa/data/processed/` | **iesire** | cartile procesate: `.pdf` + `*_summary.json`, `*_edited.json` |
| `pdfqa/data/exports/` | **iesire** | rezumatele exportate din interfata: `.pdf`, `.csv` |
| `pdfqa/data/index/` | intern | indexul vectorial Chroma, pentru intrebari |
| `pdfqa/data/history/` | **iesire** | `qa_history.csv`, `summaries_history.csv` |

Fluxul e: pui cartea in **`library/`** → o procesezi → rezumatele apar in
**`processed/`** → le exporti din interfata in **`exports/`**.

**Toate se creeaza automat** la prima pornire — nu trebuie pregatite nimic.
Nimic nu depinde de directorul de lucru curent: pornit din `C:\` sau din
`C:\Windows\Temp`, caile se rezolva corect.

**Cartile tale** merg in `pdfqa/data/library/`. Pun acolo fiecare carte `.pdf`,
cu fisierul `.txt` de bookmark-uri **cu acelasi nume**, langa el. Cand alegi
un PDF de acolo, aplicatia gaseste automat bookmark-urile.

## 5. Variabile de mediu

Toate au valori implicite - nu trebuie setate.

| Variabila | Implicit | Descriere |
|---|---|---|
| `PDFQA_DATA_DIR` | `<proiect>/data` | radacina tuturor datelor |
| `PDFQA_LIBRARY_DIR` | `<data>/library` | cartile tale neprocesate |
| `PDFQA_PROCESSED_DIR` | `<data>/processed` | cartile procesate + rezumatele lor |
| `PDFQA_EXPORTS_DIR` | `<data>/exports` | rezumate exportate |
| `PDFQA_INDEX_DIR` | `<data>/index` | indexul Chroma pentru intrebari |
| `PDFQA_HISTORY_DIR` | `<data>/history` | istoricul intrebarilor |
| `PDFQA_PROMPTS_DIR` | `<proiect>/prompts` | template-uri si preseturi |
|---|---|---|
| `CRITICISM_MODEL` | `qwen2.5:3b` | modelul pentru critica anti-halucinatii |
| `CRITICISM_MAX_SECONDS` | `60` | timp maxim per capitol |
| `CRITICISM_TIMEOUT_MULTIPLIER` | `5.0` | multiplicator timeout |
| `CRITICISM_MULTIPROC` | `0` | `1` = critica in procese separate |
| `USE_OLLAMA_GPU` | `1` | `0` = ruleaza Ollama pe CPU |
| `OLLAMA_NUM_GPU` | `1` | cate GPU-uri folosite |
| `BOOK_SUMMARY_INPUT_CHARS` | - | limita de caractere pentru rezumatul general |
| `BOOK_SUMMARY_MAX_PER_CHAPTER_CHARS` | - | maxim per capitol in rezumatul general |
| `BOOK_SUMMARY_MIN_PER_CHAPTER_CHARS` | - | minim per capitol in rezumatul general |
| `TESSERACT_PATH` | `C:\Program Files\Tesseract-OCR\tesseract.exe` | binarul Tesseract |
| `POPPLER_PATH` | `C:\poppler-25.12.0\Library\bin` | folderul Poppler (adaugat in PATH) |

## 6. Limitare cunoscuta: OCR-ul nu este conectat

Desi `pytesseract` si `pdf2image` sunt instalate si configurate, **niciun cod
nu apeleaza efectiv OCR-ul** (`convert_from_path` si `image_to_string` nu sunt
invocate). Pentru un PDF scanat, `extract_text()` intoarce gol si nu se obtin
capitole. Functionalitatea trebuie legata separat daca e nevoie.

## 7. Nota despre dependente

`reportlab` (export PDF) și `gradio-client` lipseau din `requirements.txt` vechi -
pe o mașină nouă exportul PDF ar fi crăpat la import. Acum sunt declarate explicit.
