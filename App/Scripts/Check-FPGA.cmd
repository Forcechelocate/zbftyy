@echo off
setlocal
cd /d "%~dp0..\.."
echo Program cyclone3_jtag_quality.sof ^(006EEA69^) and set user SW0 OPEN for edges.
set "demo_python=python"
if exist ".venv\Scripts\python.exe" set "demo_python=.venv\Scripts\python.exe"
"%demo_python%" "Cyclone3\USB_Blaster_Quality\host\send_image.py"
set "run_status=%errorlevel%"
pause
exit /b %run_status%
