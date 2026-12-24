@echo off
rem ===========================================================================
rem Same 9700 provider_v2_vision bridge, plus a live 1280x720 Qt window showing
rem the simulation while the brain + ACT closed loop runs.
rem
rem Use start_provider_vision_bridge.bat for the normal headless run.
rem ===========================================================================
setlocal
if not defined JIUWEN_AGX_ROOT set "JIUWEN_AGX_ROOT=E:\AGX-2.42.2.1"
set "AGX_DIR=%JIUWEN_AGX_ROOT%"
set "AGX_PY=%AGX_DIR%\python-x64\python.exe"
if not exist "%AGX_PY%" (
    echo [provider_bridge] AGX python not found: %AGX_PY%
    exit /b 1
)
set "PATH=%AGX_DIR%\python-x64;%AGX_DIR%\python-x64\Scripts;%AGX_DIR%\bin\x64;%PATH%"
set "PYTHONHOME=%AGX_DIR%\python-x64"
set "PYTHONPATH=%AGX_DIR%\bin\x64\agxpy;%AGX_DIR%\data\python\modules"
set "JIUWEN_BRIDGE_HOST=127.0.0.1"
if not defined JIUWEN_BRIDGE_PORT set "JIUWEN_BRIDGE_PORT=9700"
"%AGX_PY%" "%~dp0agx_provider_vision_bridge.py" --attempt v2_000_lll --port %JIUWEN_BRIDGE_PORT% --qt-window
