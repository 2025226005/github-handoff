@echo off
call "%~dp0Run_Python.cmd" "%~dp0region_scene\generate_dataset.py" %*
exit /b %ERRORLEVEL%
