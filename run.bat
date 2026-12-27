@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\installed.txt" (
  "%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu || goto fail
  "%PY%" -m pip install -r requirements.txt || goto fail
  copy /y requirements.txt .venv\installed.txt >nul
)
fc /b requirements.txt .venv\installed.txt >nul || (
  "%PY%" -m pip install -r requirements.txt || goto fail
  copy /y requirements.txt .venv\installed.txt >nul
)
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 || goto fail
exit /b 0
:fail
echo Check Python 3.12 and your internet connection. See the error above.
pause
exit /b 1
