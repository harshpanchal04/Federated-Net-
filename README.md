# FedNet: Distributed Decentralized Learning Orchestrator

**FedNet** is an academic-grade, fully asynchronous Federated Learning (FL) orchestrator built entirely in PyTorch. It demonstrates how isolated Edge devices can collaborative train a joint Machine Learning model without ever sharing their raw, underlying data.

## Features

* **Strict Decoupling**: Global Aggregation (`server`) and Local Edge Training (`client`) are rigorously separated.
* **Asynchronous WebSockets**: Utilizes FastAPI and `websockets` to manage Non-Blocking IO broadcasts and payload collection.
* **Native PyTorch Serialization**: Leverages `torch.save` over `io.BytesIO` streams, eliminating disk I/O latency for massive state dictionary payloads.
* **Differential Privacy (DP)**: Extensible Privacy Shield injecting tunable Gaussian noise ($\mathcal{N}(0, \sigma^2)$) into model parameters before transmission, defending against membership-inference.
* **Real-time Observability**: A dedicated Streamlit dashboard dynamically visualizing global accuracy and loss convergence across communication rounds.

---

## 🏗️ Architecture Stack

1. **Deep Learning**: PyTorch (`torch`, `torchvision`)
2. **Network Protocol**: WebSockets (`websockets`)
3. **Orchestrator Backend**: FastAPI (`fastapi`, `uvicorn`)
4. **Dashboard**: Streamlit (`streamlit`, `pandas`)

```mermaid
graph TD
    subgraph "Server (Central Aggregator)"
        A[FastAPI App]
        B[GlobalEvaluator]
        C[FederatedAveraging]
        A --> B
        A --> C
    end

    subgraph "Edge Devices (Clients)"
        D[Worker 0]
        E[Worker 1]
        F[Worker 2]
    end

    A -- "1. Broadcast Global bytes" --> D & E & F
    D & E & F -- "2. Local SGD (PyTorch)" --> D & E & F
    D & E & F -- "3. DP Gaussian Noise σ" --> D & E & F
    D & E & F -- "4. Transmit Local bytes" --> A
    C -- "5. torch.mean()" --> A
```

---

## 🚀 Execution Guide

FedNet is designed to be run concurrently across multiple terminal instances to simulate true distributed networking.

### 1. Start the Observability Dashboard
To view accuracy converging live:
```bash
streamlit run dashboard/app.py
```

### 2. Boot the Central Server
In a new terminal, launch the FastAPI Host (`ws://localhost:8000/ws/federate`):
```bash
uvicorn server.app:app --host 127.0.0.1 --port 8000
```
*The server will pause and wait until a quorum of exactly 3 clients connects.*

### 3. Attach the Edge Workers
In 3 separate terminal tabs, launch the clients. This will automatically trigger the federated rounds to begin.

```bash
# Terminal 3
python client/worker.py --client-id 0

# Terminal 4
python client/worker.py --client-id 1

# Terminal 5
python client/worker.py --client-id 2
```

---

## 🛡️ Privacy vs. Utility Tradeoff

The local edge workers support an optional Differential Privacy flag: `--noise-multiplier`.

By dialing this variance up, you explicitly inject Gaussian noise into the extracted model weights before they ever touch the network. This obscures the exact contribution of any individual MNIST image, providing strong $L_2$ privacy guarantees at the cost of global convergence speed.

* **Standard Run**: `python client/worker.py --client-id 0` $\rightarrow$ Expect ~95% Final Accuracy
* **High Privacy Run**: `python client/worker.py --client-id 0 --noise-multiplier 0.05` $\rightarrow$ Expect ~80-85% Final Accuracy

---

## 📂 Project Structure

```text
FedNet/
├── client/
│   └── worker.py       # Distributed edge training loop
├── core/
│   ├── aggregator.py   # federated_average()
│   ├── data_loader.py  # IID partitioning of MNIST
│   ├── evaluator.py    # Read-only Global Evaluation class
│   ├── model.py        # Simple CNN Architecture (<50k params)
│   └── privacy.py      # DP Gaussian noise utility
├── dashboard/
│   └── app.py          # Streamlit observability frontend
├── logs/
│   └── metrics.csv     # (Auto-generated) Server telemetry
├── scripts/
│   └── simulate_poc.py # Synchronous local PoC simulation
├── server/
│   └── app.py          # FastAPI WebSocket orchestrator
└── tests/
    ├── test_module1.py # Neural network & dataset assertions
    ├── test_module2.py # Aggregation mathematics assertions
    └── test_module4.py # Immutability & DP dtype assertions
```
