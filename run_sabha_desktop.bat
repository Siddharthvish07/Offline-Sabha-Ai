@echo off
TITLE Sabha AI - Government Offline Meeting Intelligence
COLOR 0B
echo =======================================================================
echo              SABHA AI - DESKTOP APPLICATION LAUNCHER
echo        Government-Grade Offline Meeting Intelligence Platform
echo =======================================================================
echo.
echo Initializing offline subsystems, database, and audio capture...
echo.

cd /d "%~dp0"
python run_server.py

pause
