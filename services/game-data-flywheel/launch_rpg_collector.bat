@echo off
setlocal
set "SERVICE_DIR=%~dp0"
if "%SERVICE_DIR:~-1%"=="\" set "SERVICE_DIR=%SERVICE_DIR:~0,-1%"
set "TEMP=G:\AI\airi\tmp\_pytmp"
set "TMP=G:\AI\airi\tmp\_pytmp"
if not exist "%TEMP%" mkdir "%TEMP%"
set "PYTHONPATH=%SERVICE_DIR%"

where pythonw >nul 2>&1
if %errorlevel%==0 (
  start "AIRI RPG Collector" pythonw "%SERVICE_DIR%\tools\rpg_collector_gui.py"
) else (
  python "%SERVICE_DIR%\tools\rpg_collector_gui.py"
)
endlocal
