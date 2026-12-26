@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Watermark Batch Workbench

set "PY="

if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    set PY="%LOCALAPPDATA%\Python\bin\python.exe"
)

if not defined PY (
    python -c "import sys" >nul 2>nul && set PY=python
)

if not defined PY (
    py -3 -c "import sys" >nul 2>nul && set PY=py -3
)

if not defined PY (
    echo [Error] Python 3 not found. Please install Python 3 or update this script.
    pause
    exit /b 1
)

echo Using Python: %PY%
echo Starting Watermark Batch Workbench...
echo Keep this window open while using the browser. Press Ctrl+C to stop.
echo.

%PY% "%~dp0batch_web.py" %*

if errorlevel 1 (
    echo.
    echo [Exited with error code %ERRORLEVEL%]
    pause
)
