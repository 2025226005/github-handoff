@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0.." || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
    if not errorlevel 1 goto venv
)
if defined WIND_PYTHON goto custom
where py.exe >nul 2>&1 && py -3.12 -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1 && goto launcher
for /f "delims=" %%P in ('where python.exe 2^>nul') do (
    if /i not "%%~dpP"=="%LOCALAPPDATA%\Microsoft\WindowsApps\" (
        "%%P" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
        if not errorlevel 1 (
            set "WIND_FOUND_PYTHON=%%P"
            goto system
        )
    )
)
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
) do (
    if exist "%%~P" (
        set "WIND_FOUND_PYTHON=%%~P"
        goto system
    )
)
echo Python 3.12 was not found. Install it, then run Setup_Python.cmd.
set "RESULT=1"
goto done
:venv
".venv\Scripts\python.exe" -X utf8 %*
goto save
:custom
"%WIND_PYTHON%" -X utf8 %*
goto save
:launcher
py -3.12 -X utf8 %*
goto save
:system
"%WIND_FOUND_PYTHON%" -X utf8 %*
:save
set "RESULT=%ERRORLEVEL%"
:done
popd
exit /b %RESULT%
