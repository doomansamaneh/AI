@echo off
setlocal
set "PYTHONUTF8=1"
pushd "%~dp0..\.."
if errorlevel 1 exit /b 1
python -B -u -m core.embeddings launch
set "RUN_EXIT=%ERRORLEVEL%"
popd
echo.
pause
exit /b %RUN_EXIT%
