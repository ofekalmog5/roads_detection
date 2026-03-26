@echo off
setlocal enabledelayedexpansion
title Road Detection App
echo ============================================
echo   Road Detection - Starting Application
echo ============================================
echo.

:: Find Python
set "PYTHON_EXE="
if exist "C:\Users\B\AppData\Local\Python\bin\python.exe" (
    set "PYTHON_EXE=C:\Users\B\AppData\Local\Python\bin\python.exe"
) else (
    where python >nul 2>&1 && set "PYTHON_EXE=python"
)
if not defined PYTHON_EXE (
    echo ERROR: Python not found.
    pause
    exit /b 1
)
echo Using Python: %PYTHON_EXE%
echo.

:: ── Kill existing processes on port 8000 ──
echo Stopping old processes...
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":5173 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)

:: ── Wait until port 8000 is free ──
:wait_free
netstat -ano 2>nul | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo   Waiting for port 8000 to free...
    timeout /t 1 /nobreak >nul
    goto wait_free
)
echo   Port 8000 is free.

:: ── Start backend ──
echo.
echo Starting backend server...
start "RoadDetect-Backend" cmd /k "cd /d "%~dp0" && "%PYTHON_EXE%" server_launcher.py"

:: ── Poll health endpoint until ready (max 30s) ──
echo Waiting for backend health check...
set "TRIES=0"
:poll_backend
if !TRIES! geq 30 (
    echo   WARNING: Backend did not respond after 30s. Check backend window.
    goto start_frontend
)
set /a TRIES+=1
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try{$r=Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 2;if($r.StatusCode-eq 200){exit 0}else{exit 1}}catch{exit 1}" >nul 2>&1
if !errorlevel! neq 0 (
    echo   Attempt !TRIES!/30 - not ready yet...
    goto poll_backend
)
echo   Backend is UP and healthy!

:: ── Start frontend ──
:start_frontend
echo.
echo Starting frontend dev server...
start "RoadDetect-Frontend" cmd /k "cd /d "%~dp0web_app" && npm run dev"

:: ── Poll frontend until ready (max 20s) ──
echo Waiting for frontend...
set "TRIES=0"
:poll_frontend
if !TRIES! geq 20 (
    echo   WARNING: Frontend did not respond after 20s. Check frontend window.
    goto done
)
set /a TRIES+=1
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try{$r=Invoke-WebRequest -Uri 'http://localhost:5173' -UseBasicParsing -TimeoutSec 2;if($r.StatusCode-eq 200){exit 0}else{exit 1}}catch{exit 1}" >nul 2>&1
if !errorlevel! neq 0 (
    echo   Attempt !TRIES!/20 - not ready yet...
    goto poll_frontend
)
echo   Frontend is UP!

:done
echo.
echo ============================================
echo   App is running!
echo ============================================
echo.
echo   Frontend: http://localhost:5173
echo   Backend:  http://127.0.0.1:8000/docs
echo.
echo   Close both terminal windows to stop.
echo ============================================
echo.

start "" http://localhost:5173
