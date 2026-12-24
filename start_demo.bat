@echo off
rem Double-click to start the demo. Close this window to stop it.
title NikhutRAG demo - keep this window open
cd /d "%~dp0"
set "URL=http://localhost:8501"

"%SystemRoot%\System32\curl.exe" -s -m 3 %URL%/_stcore/health 2>nul | "%SystemRoot%\System32\findstr.exe" /c:"ok" >nul
if not errorlevel 1 (
  echo The demo is already running. Opening it in the browser.
  start "" %URL%
  "%SystemRoot%\System32\timeout.exe" /t 4 >nul
  exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
  echo Python is not set up in this folder yet.
  echo Follow "Run the demo" in README.md first.
  goto failed
)
for %%M in (
  "outputs\checkpoints\banglabert-full-bangla_plus_reworded-e10-s43"
  "outputs\checkpoints\ModernBERT-base-full-ragtruth"
  "outputs\relevance\banglabert-qcheck-s42"
  "outputs\relevance\ModernBERT-base-qcheck-squad-s42"
) do if not exist "%%~M\model.safetensors" (
  echo A trained model is missing: %%~M
  echo Extract SHARE_nikhutrag_models.zip into this folder. The link is in README.md.
  goto failed
)

rem Work without internet once the two base models used by the comparison
rem models are on this PC. Until then, let them download.
set "HUB=%USERPROFILE%\.cache\huggingface\hub"
if exist "%HUB%\models--csebuetnlp--banglabert\snapshots" if exist "%HUB%\models--jhu-clsp--mmBERT-base\snapshots" set "HF_HUB_OFFLINE=1"

echo Starting the demo. The browser opens by itself.
echo The first page takes a little longer, while the models load.
echo.
echo KEEP THIS WINDOW OPEN. Closing it stops the demo.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){if((curl.exe -s -m 2 '%URL%/_stcore/health') -match 'ok'){Start-Process '%URL%';break};Start-Sleep 1}"
".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.port 8501 --server.address localhost --server.headless true --browser.gatherUsageStats false

:failed
echo.
echo The demo is not running. Read the message above.
pause
exit /b 1
