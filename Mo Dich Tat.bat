@echo off
rem Mo Dich Tat (ban chay thu). Bam dup vao tep nay.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Chua co .venv. Xem README phan cai dat.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m dichtat.app.snip_app %*
if errorlevel 1 pause
