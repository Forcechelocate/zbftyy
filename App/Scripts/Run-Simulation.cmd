@echo off
setlocal
cd /d "%~dp0..\.."
echo Running the legacy 160 x 120 UART simulation.
set "demo_python=python"
if exist ".venv\Scripts\python.exe" set "demo_python=.venv\Scripts\python.exe"
"%demo_python%" "Cyclone3\04_simulation\rehearse.py"
set "run_status=%errorlevel%"
if not "%run_status%"=="0" goto finish
start "" "Results\simulation-preview.png"
:finish
pause
exit /b %run_status%
