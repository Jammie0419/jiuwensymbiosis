@echo off
rem Launch the 215F brain + ACT live console (repo Python venv, browser).
rem Start the AGX provider vision bridge first on 127.0.0.1:9700:
rem   scripts\start_provider_vision_bridge.bat
setlocal
set "ROOT=%~dp0..\..\.."
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python venv not found: %PY%
  echo Install the repo in editable mode with GUI extras: pip install -e ".[dev,gui]"
  exit /b 1
)
"%PY%" "%ROOT%\extensions\jiuwen_agx\scripts\gui\agx_live_console.py" %*
endlocal
