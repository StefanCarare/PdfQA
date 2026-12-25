@echo off
rem ============================================================================
rem  PDF QA Assistant - instalare de la zero.
rem
rem    install.bat          -> instaleaza tot
rem    install.bat /check   -> doar verifica, nu instaleaza nimic
rem ============================================================================
setlocal
cd /d "%~dp0"
set CHECK=%~1

echo.
echo  ============================================================
echo   PDF QA Assistant - instalare
echo  ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo  [EROARE] Python nu este in PATH.
  echo          Instaleaza Python 3.10-3.12 de la https://www.python.org/downloads/
  echo          si bifeaza "Add Python to PATH".
  echo.
  pause
  exit /b 1
)
echo  [OK] Python in PATH

set TORCH_EXTRA=
set TORCH_NOTE=CPU ^(se va rula mai lent^)
nvidia-smi -L >nul 2>nul
if not errorlevel 1 (
  set TORCH_EXTRA=--index-url https://download.pytorch.org/whl/cu118
  set TORCH_NOTE=GPU NVIDIA detectat - se instaleaza torch cu CUDA
)
echo  [OK] accelerare: %TORCH_NOTE%
echo.

if exist ".venv\Scripts\python.exe" (
  echo  [OK] mediul virtual .venv exista deja
) else (
  echo  [1/4] Creez mediul virtual .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo  [EROARE] Nu am putut crea .venv
    pause
    exit /b 1
  )
)

set "PY=.venv\Scripts\python.exe"
echo  [OK] interpretor: %PY%

if /I "%CHECK%"=="/check" (
  echo.
  echo  MOD CHECK - nu instalez nimic.
  echo  .venv exista, Python merge, accelerare detectata.
  echo.
  pause
  exit /b 0
)

echo  [2/4] Actualizez pip ...
%PY% -m pip install --upgrade pip --quiet
echo  [OK] pip actualizat

echo.
echo  [3/4] Instalez torch - ATENTIE: aproximativ 2,5 GB, poate dura 5-15 minute.
echo        Nu inchide fereastra asta. Progresul apare mai jos.
echo.
%PY% -m pip install torch==2.6.0 %TORCH_EXTRA%
if errorlevel 1 (
  echo.
  echo  [ATENTIE] torch cu %TORCH_NOTE% nu s-a instalat. Continui cu restul.
  echo.
) else (
  echo  [OK] torch instalat
)

echo.
echo  [4/4] Instalez restul dependintelor ...
%PY% -m pip install -r pdfqa\requirements.txt
if errorlevel 1 (
  echo.
  echo  [EROARE] Instalarea dependintelor a esuat.
  echo          Ruleaza din nou install.bat - reia de unde a ramas.
  echo.
  pause
  exit /b 1
)

echo.
echo  Verific instalarea ...
%PY% -c "import torch; print('   torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
%PY% -c "import gradio, pypdf, langchain_community, langchain_ollama; print('   pachete principale: OK')"
%PY% -c "import pdfqa.config.paths as p; print('   proiect:', p.BASE_DIR)"

echo.
echo  ============================================================
echo   INSTALARE FINALIZATA
echo  ============================================================
echo.
echo  Porneste aplicatia cu:  run_gradio_tab.bat
echo.
echo  Verifica si Ollama:
echo     ollama serve
echo     ollama pull mistral:latest
echo     ollama pull qwen2.5:3b
echo.
pause
