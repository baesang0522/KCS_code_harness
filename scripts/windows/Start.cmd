@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist "runtime\python.exe" (
    "runtime\python.exe" -I -B -X utf8 launch.py %*
    goto done
)
if exist ".venv\Scripts\python.exe" goto ready
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -I -m venv --without-pip .venv
    if not errorlevel 1 goto ready
)
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    "%LocalAppData%\Programs\Python\Python312\python.exe" -I -m venv --without-pip .venv
    if not errorlevel 1 goto ready
)
if exist "%ProgramFiles%\Python312\python.exe" (
    "%ProgramFiles%\Python312\python.exe" -I -m venv --without-pip .venv
    if not errorlevel 1 goto ready
)
python -I -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if errorlevel 1 goto missing
python -I -m venv --without-pip .venv
if errorlevel 1 goto missing
:ready
".venv\Scripts\python.exe" -I -B -X utf8 launch.py %*
:done
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
if "%result%"=="0" if "%~1"=="" pause
exit /b %result%
:missing
echo Python 3.12 x64 with venv is required. Check the folder is writable or use the embedded ZIP.
popd
pause
exit /b 1
