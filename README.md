# Spatio-Temporal Air Quality Prediction with Bayesian Models

This work focuses on predicting air quality using spatio-temporal data collected from multiple monitoring stations.

It implements a Bayesian approach to:
- model spatial and temporal dependencies  
- quantify predictive uncertainty  

## Dataset

This project uses a subset of the UCI Beijing Multi-Site Air Quality dataset.

## Run

```bash
pip install -r requirements.txt
python main.py --run-all --raw-dir data/raw/uci_subset