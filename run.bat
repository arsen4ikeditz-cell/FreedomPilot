@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
title FreedomPillot

echo ==========================================
echo   FreedomPillot - one-click setup and launch
echo ==========================================
echo.

set "VPY=.venv\Scripts\python.exe"

rem ---------- 1) Python virtual environment ----------
if not exist "%VPY%" goto create_venv

"%VPY%" --version >nul 2>nul
if not errorlevel 1 goto venv_ok

echo [1/4] Broken virtual environment detected, recreating...
rmdir /s /q ".venv" >nul 2>nul
goto create_venv

:create_venv
echo [1/4] Creating virtual environment (.venv)...
set "SYS_PY="
py -3 --version >nul 2>nul
if not errorlevel 1 set "SYS_PY=py -3"
if not defined SYS_PY (
  python --version >nul 2>nul
  if not errorlevel 1 set "SYS_PY=python"
)
if not defined SYS_PY goto no_python
%SYS_PY% -m venv .venv
if errorlevel 1 goto venv_failed
if not exist "%VPY%" goto venv_failed
goto venv_ok

:venv_ok
echo [1/4] Python environment OK.

rem ---------- 2) dependencies ----------
"%VPY%" -c "import importlib.util as u,sys;mods='requests PIL numpy pyautogui keyboard pygetwindow pyperclip pyttsx3 vosk sounddevice'.split();sys.exit(0 if all(u.find_spec(m) for m in mods) else 1)" >nul 2>nul
if not errorlevel 1 goto deps_ok

echo [2/4] Installing dependencies (first launch may take a few minutes)...
echo.
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto deps_fallback
goto deps_verify

:deps_fallback
echo.
echo [2/4] Full requirements install failed, installing core packages...
"%VPY%" -m pip install requests pillow numpy pyautogui keyboard PyGetWindow pyperclip pyttsx3 comtypes sounddevice
"%VPY%" -m pip install "vosk>=0.3.45"
"%VPY%" -m pip install edge-tts

:deps_verify
echo.
echo [2/4] Checking installed packages...
"%VPY%" -c "import importlib.util as u,sys;mods='requests PIL numpy pyautogui keyboard pygetwindow pyperclip pyttsx3 vosk sounddevice'.split();sys.exit(0 if all(u.find_spec(m) for m in mods) else 1)" >nul 2>nul
if errorlevel 1 goto deps_failed
goto deps_ok

:deps_ok
echo [2/4] Dependencies OK.

rem ---------- 3) brain status (cloud by default; no secrets shown) ----------
if /i "%~1"=="--brain-status" goto launch
if /i "%~1"=="--setup-brain" goto launch
if /i "%~1"=="--help" goto launch
if /i "%~1"=="-h" goto launch
echo [3/4] Brain status:
"%VPY%" main.py --brain-status
if errorlevel 1 echo [3/4] Brain is not configured yet - FreedomPillot will offer the cloud setup wizard.
echo.

:launch
rem ---------- 4) launch ----------
echo [4/4] Starting FreedomPillot...
echo.
"%VPY%" main.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto app_failed
echo.
echo FreedomPillot closed.
endlocal & exit /b 0

:app_failed
echo.
echo [Error] FreedomPillot exited with code %RC%.
echo   1. Cloud brain (default): check the API key - run: run.bat --setup-brain
echo      Or in chat: /brain status, /brain key KEY, /brain provider openai^|openrouter^|gemini^|groq^|gigachat
echo   2. Local fallback (Ollama): run.bat --brain-provider ollama
echo      Needs Ollama running (ollama serve) and the vision model: ollama pull qwen3-vl:8b
echo   3. Read the error message above.
echo.
pause
endlocal & exit /b %RC%

:no_python
echo.
echo [Error] Python 3.10+ not found. Install it from https://www.python.org/downloads/
echo         During installation enable "Add python.exe to PATH".
echo.
pause
endlocal & exit /b 1

:venv_failed
echo.
echo [Error] Failed to create the virtual environment .venv.
echo         Delete the .venv folder and try again, or check your Python installation.
echo.
pause
endlocal & exit /b 1

:deps_failed
echo.
echo [Error] Some dependencies are still missing after installation.
echo         Check the Internet connection and run:
echo         "%VPY%" -m pip install -r requirements.txt
echo.
pause
endlocal & exit /b 1
