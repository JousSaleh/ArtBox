@echo off
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo Creating Python virtual environment...
  python -m venv .venv
  if errorlevel 1 goto error
)

call .venv\Scripts\activate.bat
if errorlevel 1 goto error

python -m pip install --upgrade pip
if errorlevel 1 goto error

pip install -r backend\requirements.txt
if errorlevel 1 goto error

echo.
echo Starting ArtBox at http://127.0.0.1:8000
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
if errorlevel 1 goto error

goto end

:error
echo.
echo Something went wrong. Check that Python 3.10+ is installed and read README.md.
pause
:end
endlocal
