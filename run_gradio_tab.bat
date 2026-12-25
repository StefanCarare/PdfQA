@echo off
rem Container: porneste proiectul din folderul pdfqa\ (modulul pdfqa.app)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Nu exista mediul virtual .venv - ruleaza mai intai install.bat
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pdfqa.app
if errorlevel 1 pause
