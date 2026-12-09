#!/usr/bin/env bash
# Full local pipeline: EDA/prep -> train ANN + FAISS -> test agents
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/01_data_prep_eda.py
python scripts/02_train_models.py
python scripts/03_test_agents.py
