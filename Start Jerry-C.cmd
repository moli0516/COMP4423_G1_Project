@echo off
rem Windows DeskCheck launcher. Synthetic demo by default; --real uses A's E0 model.
rem No installs or model download.
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

set "MODE=synthetic"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--real" (
  set "MODE=real"
  shift
  goto parse_args
)
if /I "%~1"=="--help" goto show_help
if /I "%~1"=="-h" goto show_help
echo Unknown argument: %~1
echo Usage: "Start Jerry-C.cmd" [--real]
pause
exit /b 2

:show_help
echo Usage: "Start Jerry-C.cmd" [--real]
echo   (default) synthetic demo; --real uses artifacts\best.pt via configs\app.json
pause
exit /b 0

:args_done
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv\Scripts\python.exe. Create a fresh venv and install requirements.txt; see docs/C_SOURCE_RELEASE.md.
  pause
  exit /b 1
)

set "PORT=%DESKCHECK_PORT%"
if not defined PORT set "PORT=8503"
".venv\Scripts\python.exe" -c "import sys;p=sys.argv[1];sys.exit(0 if p.isascii() and p.isdigit() and len(p)<=5 and 1<=int(p)<=65535 else 2)" "%PORT%" >nul 2>&1
if errorlevel 1 (
  echo DESKCHECK_PORT must be an integer from 1 to 65535.
  pause
  exit /b 2
)

if /I not "%MODE%"=="real" goto synthetic_mode

:real_mode
if not exist "artifacts\best.pt" (
  echo Real mode requires the released checkpoint at "%ROOT%artifacts\best.pt". See docs/REAL_MODEL_INTEGRATION.md. No checker ran and no synthetic fallback was started.
  pause
  exit /b 3
)
set "DESKCHECK_REAL_CONFIG=%ROOT%configs\app.json"
echo Real model mode: DESKCHECK_REAL_CONFIG=%DESKCHECK_REAL_CONFIG%
".venv\Scripts\python.exe" -B scripts/check_c_setup.py --profile ui --port %PORT% --real-config "configs/app.json"
goto check_result

:synthetic_mode
echo Synthetic demo mode ^(pass --real to use artifacts\best.pt^).
".venv\Scripts\python.exe" -B scripts/check_c_setup.py --profile ui --port %PORT%

:check_result
if errorlevel 1 (
  echo Setup check failed. Read the diagnostic above. No server was started.
  pause
  exit /b 1
)
echo Serving DeskCheck at http://127.0.0.1:%PORT% ^(Ctrl+C stops this server^)
".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=%PORT% --server.maxUploadSize=32 --browser.gatherUsageStats=false
endlocal

