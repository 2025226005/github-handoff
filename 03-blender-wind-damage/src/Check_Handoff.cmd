@echo off
call "%~dp0Run_Python.cmd" "%~dp0Check_Handoff.py" %*
exit /b %ERRORLEVEL%
