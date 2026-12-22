@echo off
call "%~dp0Run_Python.cmd" "%~dp0..\setup_python.py" %*
exit /b %ERRORLEVEL%
