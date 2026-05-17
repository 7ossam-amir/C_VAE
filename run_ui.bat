@echo off
cd /d "%~dp0"
echo Starting CVAE Date Generator UI...
echo.
echo Open this URL in your browser:
echo http://127.0.0.1:7860
echo.
echo Keep this window open while using the UI.
echo Press Ctrl+C here to stop the server.
echo.
py -3 -m ui.server --host 127.0.0.1 --port 7860
if errorlevel 1 (
  echo.
  echo py launcher failed, trying Miniconda Python...
  C:\Users\Hossam\Miniconda3\python.exe -m ui.server --host 127.0.0.1 --port 7860
)
pause

