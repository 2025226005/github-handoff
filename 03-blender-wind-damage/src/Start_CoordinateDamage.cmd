@echo off
call "%~dp0Run_Python.cmd" "%~dp0region_scene\generate_coordinate_pair.py" %*
exit /b %ERRORLEVEL%
