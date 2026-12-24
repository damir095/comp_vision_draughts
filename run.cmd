@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if /i "%~1"=="test" goto tests
python app.py
if errorlevel 1 pause

exit /b
:tests
python -m unittest -v
exit /b %errorlevel%
