@echo off
rem Alias for a forced restart: start_agx_demo.bat now always kills the old
rem bridge/console and releases ports 9700/9701/8771 before starting.
call "%~dp0start_agx_demo.bat" %*
exit /b %ERRORLEVEL%
