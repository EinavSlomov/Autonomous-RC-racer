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

REM Ensure all dependencies (including new additions) are installed
echo [2/3] Checking/installing dependencies from requirements.txt...
"venv\Scripts\python.exe" -m pip install -q -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo [3/3] Checking port 8000 and starting server on http://localhost:8000 ...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING" 2^>nul') do (
    tasklist /FI "PID eq %%p" /FI "IMAGENAME eq python.exe" 2>nul | findstr /I "python.exe" >nul && (
        echo       Stopping stale Python server on port 8000 ^(PID %%p^)...
        taskkill /PID %%p /F >nul 2>&1
    )
)
netsh advfirewall firewall show rule name="AutonomousRacer8000" >nul 2>&1
if %errorlevel% neq 0 (
    echo       Adding Windows Firewall inbound rule for port 8000 ^(AutonomousRacer8000^)...
    netsh advfirewall firewall add rule name="AutonomousRacer8000" dir=in action=allow protocol=TCP localport=8000 >nul 2>&1
)
for /f "delims=" %%i in ('"venv\Scripts\python.exe" -c "from src.main import _get_lan_ip; print(_get_lan_ip())" 2^>nul') do set "LAN_IP=%%i"
if not "%LAN_IP%"=="" echo       Mobile URL (LAN): http://%LAN_IP%:8000
echo Press Ctrl+C in this window to stop the server.
echo.

REM Start external AI Inference Microservice on port 8001 in background
start "RL-AI-Server" /b "venv\Scripts\python.exe" -m uvicorn src.ai_server.server:app --host 127.0.0.1 --port 8001

REM Open default browser shortly after server starts
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:8000"

"venv\Scripts\python.exe" -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir src --reload-dir config --reload-dir web
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Server exited with an error.
    pause
)
