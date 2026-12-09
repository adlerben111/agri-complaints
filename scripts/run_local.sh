#!/usr/bin/env bash
# Start API + the four Streamlit apps without Docker (ports 8000, 8501-8504)
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
uvicorn api.main:app --port 8000 &
sleep 3
export API_URL=http://localhost:8000
streamlit run apps/platform_app.py --server.port 8500 &
streamlit run apps/eda_dashboard.py --server.port 8501 &
streamlit run apps/classifier_app.py --server.port 8502 &
streamlit run apps/rag_app.py --server.port 8503 &
streamlit run apps/agents_app.py --server.port 8504 &
wait
