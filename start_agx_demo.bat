@echo off
setlocal EnableExtensions
chcp 65001 >nul
title 215F 大脑 x ACT 小脑 - 启动 / 重启

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "SCRIPTS=%ROOT%\extensions\jiuwen_agx\scripts"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
set "BRIDGE_BAT=%SCRIPTS%\start_provider_vision_bridge.bat"
set "STACK_CHECK=%SCRIPTS%\check_live_stack.py"
set "STOP_STACK=%SCRIPTS%\stop_live_stack.py"
set "CONSOLE=%SCRIPTS%\gui\agx_live_console.py"
set "CONFIG=%ROOT%\extensions\jiuwen_agx\configs\agx_excavator\agx_excavator.215f.brain-e2e.local.yaml"
if not exist "%CONFIG%" set "CONFIG=%ROOT%\extensions\jiuwen_agx\configs\agx_excavator\agx_excavator.215f.brain-e2e-act.yaml"

if not exist "%VENV_PY%" (
    echo [ERROR] Python venv not found: %VENV_PY%
    echo Install first: pip install -e ".[dev,gui]"
    pause
    exit /b 1
)
if not exist "%BRIDGE_BAT%" (
    echo [ERROR] Bridge launcher not found: %BRIDGE_BAT%
    pause
    exit /b 1
)
if not exist "%STACK_CHECK%" (
    echo [ERROR] Stack checker not found: %STACK_CHECK%
    pause
    exit /b 1
)
if not exist "%STOP_STACK%" (
    echo [ERROR] Stack stopper not found: %STOP_STACK%
    pause
    exit /b 1
)
if not exist "%CONSOLE%" (
    echo [ERROR] Console script not found: %CONSOLE%
    pause
    exit /b 1
)
if not exist "%CONFIG%" (
    echo [ERROR] Config not found: %CONFIG%
    pause
    exit /b 1
)

rem ---- 0) Always stop old bridge/console and free the ports first ----
echo [0/3] Stopping old bridge / console and releasing ports 9700/9701/8771...
"%VENV_PY%" "%STOP_STACK%" --quiet
if errorlevel 1 (
    echo [WARN] Some ports may still be occupied; retrying cleanup...
    "%VENV_PY%" "%STOP_STACK%" --wait 10
    if errorlevel 1 (
        echo [ERROR] Could not free ports 9700/9701/8771.
        pause
        exit /b 1
    )
)

rem ---- 1) Start a fresh bridge process ----
echo [1/3] Starting AGX provider_v2_vision simulation bridge (minimized window)...
start "AGX 215F Provider Bridge" /min cmd /c call "%BRIDGE_BAT%"
set /a WAIT_COUNT=0
:wait_bridge
"%VENV_PY%" "%STACK_CHECK%" --bridge --wait 1 >nul 2>&1
if not errorlevel 1 goto bridge_up
set /a WAIT_COUNT+=1
if %WAIT_COUNT% GEQ 120 goto bridge_timeout
ping -n 2 127.0.0.1 >nul
goto wait_bridge

:bridge_timeout
echo.
echo [ERROR] Bridge did not open 127.0.0.1:9700/9701 within 120s.
echo Run this manually to see why it failed:
echo    %BRIDGE_BAT%
pause
exit /b 1

:bridge_up
echo       Simulation bridge ready: 127.0.0.1:9700 / live stream 9701

rem ---- 2) Start console in this window ----
echo [2/3] Starting live console (browser will open automatically)...
echo [3/3] Enter a natural-language task in the page and click Start.
echo       Ctrl+C or closing this window stops the console.
echo.
"%VENV_PY%" "%CONSOLE%" --config "%CONFIG%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] Console exited with code %RC%
)
endlocal
exit /b %RC%
