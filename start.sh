#!/bin/sh
# Exit immediately if any command below fails instead of hiding crashes
set -e
# Start FastAPI privately on 127.0.0.1:8000 (internal only, hidden from internet)
# Trailing '&' runs it in the background so the script continues to Streamlit
python -m uvicorn main:app --host 127.0.0.1 --port 8000 &
# 'exec' hands main container control to Streamlit for clean 'docker stop' shutdowns
# 0.0.0.0:7860 exposes the UI publicly (Hugging Face Spaces default port)
# headless=true stops Streamlit from trying to open a browser inside Linux
exec python -m streamlit run app.py --server.address=0.0.0.0 --server.port=7860 --server.headless=true