@echo off
setlocal
cd /d "%~dp0..\.."
echo Live FPGA edges: use video160.sof or bulk_video.sof. Press Q in the preview to stop.
set "demo_python=python"
if exist ".venv\Scripts\python.exe" set "demo_python=.venv\Scripts\python.exe"
"%demo_python%" "Cyclone3\FPGA_Bulk_Video\host\live_video.py" 0 --frames 0
set "run_status=%errorlevel%"
pause
exit /b %run_status%
