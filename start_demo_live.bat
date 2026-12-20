@echo off
rem Starts the demo and gets new versions from GitHub by itself.
rem On the day of the demo, use start_demo.bat instead: that one never changes.
cd /d "%~dp0"
venv\Scripts\python.exe live_demo.py
if errorlevel 1 pause
