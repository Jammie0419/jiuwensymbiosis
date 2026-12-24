@echo off
rem ===========================================================================
rem provider_v2_vision-hosted 9700 bridge for the brain + base_2 visual loop.
rem Uses the ACT team's environment, camera rig and bucket_new URDF; the brain
rem (repo venv) connects to 127.0.0.1:9700 with its unchanged RemoteSimBackend.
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
"%AGX_PY%" "%~dp0agx_provider_vision_bridge.py" --attempt v2_000_lll --port %JIUWEN_BRIDGE_PORT%
