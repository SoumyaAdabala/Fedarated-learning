🔋 Federated Learning for Battery SOC Estimation

This project implements and compares Centralized, Isolated, and Federated Learning (FL) approaches for State of Charge (SOC) estimation in EV batteries using an LSTM model.
The focus is on handling Non-IID data while preserving data privacy across clients.

📁 Project Structure
1_feature_engineering.py
→ Data preprocessing, feature extraction, normalization, and client-wise split
2_train_centralized.ipynb
→ Train a single model on all data (upper benchmark)
3_train_isolated.ipynb
→ Train separate models per client (local baseline)
4_Train_Federated.ipynb
→ Federated Learning using Flower (FedAvg / FedProx)
⚙️ Setup
pip install numpy pandas matplotlib scikit-learn tensorflow flwr
▶️ How to Run
Preprocess data:
python 1_feature_engineering.py
Run notebooks in order:
Centralized training
Isolated training
Federated training
🧠 Methodology
Model: LSTM (time-series based SOC estimation)
Data split into multiple clients (Non-IID setting)
FL setup:
Multiple clients
Communication rounds
Local training + global aggregation
📊 Comparison
Approach	Performance	Privacy
Centralized	Highest	Low
Isolated	Lowest	High
Federated	Near-best	High
🎯 Objective

Demonstrate that Federated Learning achieves near-centralized accuracy while ensuring privacy-preserving distributed training.
