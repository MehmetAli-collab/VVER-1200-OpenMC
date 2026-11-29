@echo off
title VVER-1200 OpenMC Interactive Reactor Workbench
setlocal

set "WORKBENCH_DIR=%~dp0"
if "%WORKBENCH_DIR:~-1%"=="\" set "WORKBENCH_DIR=%WORKBENCH_DIR:~0,-1%"
set "HOST=127.0.0.1"
set "PORT=8080"
set "URL=http://%HOST%:%PORT%"

echo ============================================================================
echo   VVER-1200 OpenMC Interactive Reactor Workbench
echo   Server URL : %URL%
echo   Working Dir: %WORKBENCH_DIR%
echo   Press Ctrl+C in this window to stop the OpenMC server.
echo ============================================================================
echo.

REM Wait until 127.0.0.1:8080 is actually listening (handles cold WSL startup), then open default browser
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 40;$i++){try{$c=New-Object Net.Sockets.TcpClient('%HOST%',%PORT%);$c.Close();Start-Process '%URL%';break}catch{Start-Sleep -Milliseconds 500}}"

REM Start server.py inside WSL (openmc-env) with live unbuffered logs
wsl --cd "%WORKBENCH_DIR%" -- bash -lc "export OPENMC_CROSS_SECTIONS=\"${OPENMC_CROSS_SECTIONS:-$HOME/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml}\"; \"${MICROMAMBA_EXE:-$HOME/bin/micromamba}\" run -n openmc-env python -u server.py --host %HOST% --port %PORT%"

echo.
echo Workbench server stopped. Press any key to close this window...
pause >nul
endlocal
