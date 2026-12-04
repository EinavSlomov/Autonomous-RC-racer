@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   Autonomous FPV RC Racer - One-Click Launcher
echo   Warm Daylight Racing Studio (localhost:8000)
echo ==================================================
echo.

REM Detect Python 3.10+ (prefer Windows py launcher to avoid Store alias)
set "PYTHON_CMD="
py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if %errorlevel% equ 0 (
    set "PYTHON_CMD=py -3"
) else (
    python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if %errorlevel% equ 0 (
        set "PYTHON_CMD=python"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python 3.10+ was not found on your system.
    echo Please install Python 3.10 or newer from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked.
    pause
    exit /b 1
)

REM Create virtual environment on first run
if not exist "venv\Scripts\python.exe" (
    echo [1/3] Creating local Python virtual environment...
    %PYTHON_CMD% -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call "venv\Scripts\activate.bat"

REM Install dependencies if missing
"venv\Scripts\python.exe" -c "import fastapi, uvicorn, cv2, numpy, yaml, pytest" >nul 2>&1
if %errorlevel% neq 0 (
    echo [2/3] Installing dependencies from requirements.txt...
    "venv\Scripts\python.exe" -m pip install --upgrade pip
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Dependencies already installed.
)

echo [3/3] Starting server on http://localhost:8000 ...
for /f "delims=" %%i in ('"venv\Scripts\python.exe" -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('10.255.255.255',1)); print(s.getsockname()[0]); s.close()" 2^>nul') do set "LAN_IP=%%i"
if not "%LAN_IP%"=="" echo       Mobile URL: http://%LAN_IP%:8000
echo Press Ctrl+C in this window to stop the server.
echo.

REM Open default browser shortly after server starts
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:8000"

"venv\Scripts\python.exe" -m uvicorn src.main:app --host 0.0.0.0 --port 8000
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Server exited with an error.
    pause
)
