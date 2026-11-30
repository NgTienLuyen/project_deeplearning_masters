@echo off
REM Chay ung dung demo phan doan polyp (Streamlit). Mo trinh duyet tai http://localhost:8501
cd /d "%~dp0"
start "" http://localhost:8501
py -m streamlit run demo\app.py --server.port 8501
pause
