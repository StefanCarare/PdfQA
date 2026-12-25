# PDF QA Assistant

Asistent local pentru citirea, rezumarea și întrebarea cărților în format PDF.
Rulează complet pe mașina ta, folosind Ollama pentru modelul de limbaj și HuggingFace
pentru embeddings. Toate datele rămân local — nimic nu este trimis în cloud.

---

## Structura tab-urilor

| Tab | Ce face |
|-----|---------|
| **Upload PDF** | Încarcă un PDF, alege capitolele de procesat, rulează rezumarea pe capitole (cu critic anti-halucinație opțională). |
| **Rezumate** | Încarcă, editează, salvează și exportă rezumatele generate. |
| **Întrebări și Răspunsuri** | Pune întrebări despre cartea selectată, folosește șabloane de întrebare, căutare termen și explicație de citate. |
| **Bibliotecă** | Vizualizează toate cărțile disponibile (procesate / neprocesate), actualizează lista și resetează vectorstore-ul.

---

## Instalare de la zero

### 1. Preconditions

- **Python 3.10 – 3.12** (cu „Add to PATH” bifat la instalare)
- **Ollama** instalat și rulând ca serviciu local (`ollama serve` pe portul 11434)
- O placă video **NVIDIA CUDA** este recomandată (dacă nu este detectată, se rulează pe CPU, mult mai lent)

### 2. Rulează instalatorul

Deschide `cmd` sau `PowerShell` în folderul aplicației și rulează:

```cmd
install.bat
```

Instalatorul va:
1. Verifica dacă Python este în PATH
2. Detecta GPU NVIDIA (dacă există, instalează PyTorch cu CUDA; altfel CPU)
3. Crea mediul virtual `.venv`
4. Instala PyTorch (~2,5 GB, poate dura 5–15 minute)
5. Instala restul dependințelor din `pdfqa/requirements.txt`
6. Verifica instalația

Doar pentru verificare (fără instalare):

```cmd
install.bat /check
```

### 3. Modele Ollama necesare

Înainte de prima utilizare, descărcați modelele Ollama:

```powershell
ollama pull qwen2.5:7b      # model principal pentru rezumate și întrebări
ollama pull qwen2.5:3b      # model pentru criticul anti-halucinație
```

Puteți schimba modelul principal prin variabila de mediu `LLM_MODEL` (vezi mai jos).

### 4. Pornirea aplicației

```cmd
run_gradio_tab.bat
```

Aceasta pornește serverul Gradio local (implicit `http://127.0.0.1:7860`) și deschide browserul automat.

---

## Cum se folosește — pas cu pas

### A. Upload PDF → Rezumare

1. Pune fișierul `.pdf` și opțional (dar recomandat) un fișier de bookmark-uri `.txt` (cu același nume de stem) în `data/library/`.
2. Deschide tabul **Upload PDF**.
3. Selectează fișierul PDF din lista de încărcare.
4. Alege nivelul de procesare (1 = Rapid, 5 = Complet).
5. Bifează capitolele pe care vrei să le rezumezi (sau „Toate capitolele”).
6. Apasă **Procesează PDF**.
7. Rezumatele sunt scrise în `data/procesat/<carte>.pdf_summary.json`.

> **Notă despre bookmark-uri:** Fișierul `.txt` de bookmark-uri are formatul `Titlu Capitol<TAB>NumarPagina` pe fiecare linie. Permite impărțirea exactă pe capitole.

### B. Rezumate

1. Deschide tabul **Rezumate**.
2. Selectează cartea din dropdown (se preselectează automat ultima carte procesată).
3. Apasă **Încarcă Rezumatul** — textul apare în editor.
4. Editează direct în editor, apoi **Salvează Modificările** (se scrie în `_edited.json`).
5. Exportă ca CSV sau PDF dacă vrei.

### C. Întrebări și Răspunsuri

1. Deschide tabul **Întrebări și Răspunsuri**.
2. Selectează cartea activă pentru întrebări (dropdown).
3. Apasă **Încarcă cartea aleasă**.
4. Scrie o întrebare sau alegi un șablon din lista predefinită.
5. Apasă **Trimite întrebarea** — răspunsul apare cu sursele (capitol + pagini).

Suplimentar:
- **Căutare termen** — caută un cuvânt/expresie în carte, cu opțiune de grupare a aparițiilor apropiate.
- **Explică un citat** — introduce un citat din carte pentru a-l vedea explicat în detaliu.
- Schimbă modelul de întrebări din dropdown-ul dedicat.

### D. Bibliotecă

- Tabelul stânga arată toate cărțile din `data/library/` cu titlu, număr capitole, dimensiune și stare (Procesat / Neprocesat).
- **Actualizează informațiile** reîncarcă lista.
- **Reset Vectorstore** / **Reset Soft** — unelte de admin pentru curățarea indexului vectorial Chroma.

> Pentru a selecta o carte pentru QA sau Rezumate, folosește dropdownurile din cele două tab-uri respective ( Biblioteca este doar vizualizare + admin ).

---

## Structura directorelor (`data/`)

```
data/
├── library/        # INTRARE: PDF-urile tale + .txt de bookmark-uri
├── processed/      # IESIRE: PDF-urile procesate + _summary.json + _edited.json
├── exports/        # Rezumatele exportate (CSV / PDF)
├── index/          # Indexul vectorial Chroma (pentru întrebări)
├── history/        # Istoricul întrebărilor și rezumatelor (CSV)
└── logs/           # Jurnalele aplicației
```

Toate căile pot fi suprascrise prin variabile de mediu (vezi `pdfqa/config/paths.py`).

---

## Variabile de mediu utile

| Variabilă | Implicit | Descriere |
|-----------|----------|-----------|
| `LLM_MODEL` | `qwen2.5:7b` | Modelul Ollama folosit pentru rezumate și întrebări |
| `CRITICISM_MODEL` | `qwen2.5:3b` | Modelul mic pentru criticul anti-halucinație |
| `USE_OLLAMA_GPU` | `1` | Folosește GPU pentru Ollama (`0` = dezactivează) |
| `OLLAMA_NUM_GPU` | `1` | Numărul de GPU-uri pentru Ollama |
| `GRADIO_PORT` | `7860` | Portul serverului Gradio |
| `GRADIO_SHARE` | `0` | `1` activează tunelul public Gradio (necesită internet) |

Exemplu (PowerShell):
```powershell
$env:LLM_MODEL="qwen2.5:3b"
```

---

## Depanare

**„100% CPU, GPU la 0%” în timpul rezumării**  
Asigură-te că serverul Ollama rulează cu CUDA. Pornește `ollama ps` — ar trebui să arate `100% GPU`, nu `100% CPU`. Dacă arată CPU, oprește și repornește Ollama, apoi verifică instalarea PyTorch cu CUDA (rulă `install.bat` din nou).

**Portul 11434 deja folosit**  
Ollama e deja pornit. Oprește toate procesele `ollama.exe` și `ollama app.exe` din Task Manager, apoi repornește cu `ollama serve`.

**Nu se găsesc modelele Ollama**  
Rulează `ollama list`. Dacă lista e goală, descarcă modelele: `ollama pull qwen2.5:7b`.

---

## Dezvoltare rapidă

```powershell
# Verificare instalație fără modificări
install.bat /check

# Pornire
run_gradio_tab.bat

# Rulează linter-ul (ruff este în requirements)
.venv\Scripts\python.exe -m ruff check pdfqa/
```

---

## Licență

Proiect local, destinat folosirii personal / educational.