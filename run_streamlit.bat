@echo off
REM ---------------------------------------------------------------------------
REM Launch the ENF Video Authentication Streamlit demo.
REM Double-click this file, or run it from a terminal. It switches to its own
REM folder first, so it works no matter where it is called from, and it calls
REM the active Python environment so the correct interpreter is always used.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
python -m streamlit run ENF_Video_Authentication.py
pause
