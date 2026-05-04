# 🔋 Federated Learning for Battery SOC Estimation

This project implements and compares:

- **Centralized Learning**
- **Isolated (Local) Learning**
- **Federated Learning (FL)**

for **State of Charge (SOC) estimation** in EV batteries using an **LSTM model**.

The focus is on handling **Non-IID data distributions** while preserving **data privacy** across clients.

---

## 📌 Objective

Demonstrate that **Federated Learning achieves near-centralized accuracy** while ensuring **privacy-preserving distributed training**.

---

## 🧠 Methodology

- **Model**: LSTM (time-series SOC estimation)
- **Features**: Voltage, current, power, temperature, balancing signals
- **Data Setup**:
  - Data split across multiple clients
  - Each client represents a different battery/vehicle
  - Naturally **Non-IID distribution**

---

## ⚙️ Learning Approaches

| Approach        | Description                                   | Performance | Privacy |
|----------------|-----------------------------------------------|------------|--------|
| Centralized    | Train on pooled data                          | Highest    | Low    |
| Isolated       | Train separate model per client               | Lowest     | High   |
| Federated (FL) | Train collaboratively via model aggregation   | Near-best  | High   |

---

## 🔄 Federated Learning Setup

- Framework: **Flower**
- Clients: **10**
- Communication Rounds: **30**
- Local Epochs: **10**
- Model: **LSTM**
- Aggregation: **FedAvg / FedProx**
- Data remains **local to clients**

---

## 📁 Project Structure
