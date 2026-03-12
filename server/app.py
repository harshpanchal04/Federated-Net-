"""FedNet Server — FastAPI Orchestrator.

This module exposes a WebSocket endpoint at ``/ws/federate`` where clients
connect to participate in Federated Averaging rounds.

The server manages:
1.  **Quorum**: Waiting until exactly 3 clients connect.
2.  **Broadcast**: Serializing the global model weights into a binary stream
    and distributing them simultaneously to all clients.
3.  **Collection**: Waiting up to 300 seconds for clients to return their
    locally-updated weights.
4.  **Aggregation**: Using :func:`~core.aggregator.federated_average` to
    combine the updates.
5.  **Evaluation**: Using :class:`~core.evaluator.GlobalEvaluator` to compute
    and log accuracy over 5 total rounds.

Usage
-----
Run via Uvicorn from the project root:
    uvicorn server.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import os
import subprocess
import json
from datetime import datetime
from typing import Dict, List, Set, Any

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.aggregator import federated_average
from core.data_loader import get_test_dataloader
from core.evaluator import GlobalEvaluator
from core.model import SimpleCNN

# ---- Constants & Logging ---------------------------------------------------
NUM_REQUIRED_CLIENTS: int = 3
NUM_ROUNDS: int = 5
CLIENT_TIMEOUT_SEC: float = 300.0

# Store logs here temporarily to transmit over the UI websocket
LOG_BUFFER: List[str] = []

class UILogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        LOG_BUFFER.append(msg)
        # Keep buffer from blowing up memory indefinitely
        if len(LOG_BUFFER) > 1000:
            LOG_BUFFER.pop(0)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | SERVER | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(), UILogHandler()]
)
logger: logging.Logger = logging.getLogger("FedNet.server")

# ---- Global State ----------------------------------------------------------
app: FastAPI = FastAPI(title="FedNet Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimulationParams(BaseModel):
    noise_multiplier: float = 0.001

# Track globally
current_noise_multiplier: float = 0.0


class ConnectionManager:
    """Manages active WebSockets and signals when quorum is reached."""

    def __init__(self) -> None:
        self.active_connections: Set[WebSocket] = set()
        self.quorum_event: asyncio.Event = asyncio.Event()

    async def connect(self, websocket: WebSocket) -> None:
        """Accept a new connection and check for quorum."""
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(
            "Client connected. Active: %d/%d",
            len(self.active_connections),
            NUM_REQUIRED_CLIENTS,
        )

        if len(self.active_connections) >= NUM_REQUIRED_CLIENTS:
            self.quorum_event.set()

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a connection."""
        self.active_connections.discard(websocket)
        logger.warning(
            "Client disconnected. Active: %d/%d",
            len(self.active_connections),
            NUM_REQUIRED_CLIENTS,
        )

    async def broadcast_bytes(self, payload: bytes) -> None:
        """Send a binary message to all active clients concurrently."""
        async def safe_send(ws: WebSocket):
            try:
                await ws.send_bytes(payload)
            except Exception:
                pass

        tasks = [
            asyncio.create_task(safe_send(ws))
            for ws in self.active_connections
        ]
        if tasks:
            await asyncio.gather(*tasks)

    async def receive_all_bytes(self, timeout: float) -> List[bytes]:
        """Wait for exactly one binary message from every active client."""
        tasks = [
            asyncio.create_task(ws.receive_bytes())
            for ws in self.active_connections
        ]
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks), timeout=timeout
            )
            return list(results)
        except asyncio.TimeoutError:
            logger.error("Timeout: Not all clients responded within %ds.", timeout)
            raise


manager = ConnectionManager()


# ---- Utility serialization functions ---------------------------------------
def serialize_state_dict(state_dict: Dict[str, torch.Tensor]) -> bytes:
    """Serialize a PyTorch state_dict straight to bytes."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def deserialize_state_dict(payload: bytes) -> Dict[str, torch.Tensor]:
    """Deserialize bytes back into a CPU-mapped PyTorch state_dict."""
    buf = io.BytesIO(payload)
    # weights_only=True defends against arbitrary code execution (unpickling)
    return torch.load(buf, map_location="cpu", weights_only=True)


# ---- Background Orchestration Task -----------------------------------------
async def run_federation_loop() -> None:
    """The central FedAvg loop running in the background."""
    while True:
        try:
            logger.info("Waiting for %d clients...", NUM_REQUIRED_CLIENTS)
            await manager.quorum_event.wait()
            logger.info("Quorum reached! Starting federation pipeline.")
        
            # Initialize Core ML components
            global_model = SimpleCNN()
            test_loader = get_test_dataloader(batch_size=256)
            evaluator = GlobalEvaluator(global_model, test_loader)
        
            accuracy_0, loss_0 = evaluator.evaluate()
            logger.info(
                "Round 0 (Untrained) — Accuracy: %.2f%% | Loss: %.4f",
                accuracy_0 * 100,
                loss_0,
            )
        
            # Ensure logs directory exists
            os.makedirs("logs", exist_ok=True)
            metrics_file = "logs/metrics.csv"
            
            # Initialize / Clear metrics file
            with open(metrics_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["round", "accuracy", "loss"])
                # Log Round 0 (untrained baseline)
                writer.writerow([0, accuracy_0 * 100, loss_0])
        
            # 5 Rounds of Asynchronous FedAvg
            for rnd in range(1, NUM_ROUNDS + 1):
                logger.info("-" * 40)
                logger.info("Round %d / %d", rnd, NUM_ROUNDS)
                logger.info("-" * 40)
        
                # 1. Broadcast Global Weights
                logger.info("Serializing and broadcasting global model...")
                global_bytes = serialize_state_dict(global_model.state_dict())
                await manager.broadcast_bytes(global_bytes)
        
                # 2. Wait for Local Updates
                logger.info("Waiting up to %ds for client updates...", CLIENT_TIMEOUT_SEC)
                try:
                    client_payloads = await manager.receive_all_bytes(CLIENT_TIMEOUT_SEC)
                except Exception as e:
                    logger.error("Federation failed during round %d: %s", rnd, e)
                    raise e
                logger.info("Received %d payload(s).", len(client_payloads))
        
                # 3. Deserialize and Aggregate
                client_sds = [deserialize_state_dict(p) for p in client_payloads]
                averaged_sd = federated_average(client_sds)
                global_model.load_state_dict(averaged_sd)
                logger.info("Aggregation complete. Evaluating...")
        
                # 4. Global Evaluation
                accuracy, avg_loss = evaluator.evaluate()
                logger.info(
                    "Round %d complete — Accuracy: %.2f%% | Loss: %.4f",
                    rnd,
                    accuracy * 100,
                    avg_loss,
                )
                
                # --- METRICS PERSISTENCE ---
                with open(metrics_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([rnd, accuracy * 100, avg_loss])
        
            # Save run to history
            logger.info("=" * 40)
            logger.info("Federation completed. Shutting down clients.")
            
            history_file = "logs/history.json"
            history_entry = {
                "timestamp": datetime.now().isoformat(),
                "noise_multiplier": current_noise_multiplier,
                "final_accuracy": accuracy * 100,
                "final_loss": avg_loss
            }
            
            history_data = []
            if os.path.exists(history_file):
                try:
                    with open(history_file, "r") as f:
                        history_data = json.load(f)
                except:
                    pass
            history_data.append(history_entry)
            with open(history_file, "w") as f:
                json.dump(history_data, f, indent=2)
                
            await manager.broadcast_bytes(b"DONE")
            await asyncio.sleep(1)

        except Exception as e:
            logger.error("Federation loop encountered a fatal error: %s", e)
            await asyncio.sleep(1)
            
        finally:
            # Always reset state cleanly regardless of success or crash
            manager.quorum_event.clear()
            manager.active_connections.clear()


@app.on_event("startup")
async def startup_event() -> None:
    """Launch the federation background loop when FastAPI starts."""
    # Run the orchestration loop asynchronously so it doesn't block the web server
    asyncio.create_task(run_federation_loop())


# ---- WebSocket Endpoint ----------------------------------------------------
@app.websocket("/ws/federate")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Accept and park client connections indefinitely."""
    await manager.connect(websocket)
    try:
        # Keep the connection alive arbitrarily; the orchestration loop
        # dictates the receive/send calls directly via the ConnectionManager.
        while True:
            # We wait here just to keep the socket open. The actual
            # logic is commanded by `manager.receive_all_bytes()`
            await asyncio.sleep(1)
            # Alternatively we could await websocket.receive(), but we want
            # synchronized batched receives in `receive_all_bytes`.
    except WebSocketDisconnect:
        manager.disconnect(websocket)
# ---- Frontend Control Endpoints --------------------------------------------
@app.get("/api/telemetry")
async def get_telemetry() -> List[Dict[str, Any]]:
    """Return the telemetry parsed from metrics.csv for the UI."""
    metrics_file = "logs/metrics.csv"
    if not os.path.exists(metrics_file):
        return []

    data = []
    try:
        with open(metrics_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append({
                    "round": int(row["round"]),
                    "accuracy": float(row["accuracy"]),
                    "loss": float(row["loss"])
                })
    except Exception as e:
        logger.error("Failed to read telemetry: %s", e)
    return data


@app.get("/api/history")
async def get_history() -> List[Dict[str, Any]]:
    """Return the historical execution log for UI."""
    history_file = "logs/history.json"
    if not os.path.exists(history_file):
        return []
    try:
        with open(history_file, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to read history: %s", e)
    return []


@app.websocket("/ws/logs")
async def websocket_logs(websocket: WebSocket) -> None:
    """Stream stdout logs to the React UI Console."""
    await websocket.accept()
    last_idx = 0
    try:
        while True:
            # Send any new logs linearly
            if last_idx < len(LOG_BUFFER):
                new_logs = LOG_BUFFER[last_idx:]
                last_idx = len(LOG_BUFFER)
                for line in new_logs:
                    await websocket.send_text(line)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


def spawn_clients(noise_multiplier: float) -> None:
    """Uses subprocess to programmatically run 3 background workers."""
    # Start 3 client background processes natively. Pipe stdout to devnull
    # to avoid blowing up the Uvicorn terminal; we rely on the UI log handler.
    # Actually wait we need to capture their logs!
    
    def run_worker_and_log(client_id: int):
        cmd = [
            sys.executable, "client/worker.py", 
            "--client-id", str(client_id), 
            "--noise-multiplier", str(noise_multiplier)
        ]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if proc.stdout is not None:
            # Read line organically and manually push to LOG_BUFFER
            for line in iter(proc.stdout.readline, ""):
                if line:
                    clean_line = line.strip()
                    LOG_BUFFER.append(clean_line)
                    # Keep buffer clean
                    if len(LOG_BUFFER) > 1000:
                        LOG_BUFFER.pop(0)
                        
    import threading
    import sys
    
    # Needs to spawn the stdout consumers in threads so they don't block
    for i in range(NUM_REQUIRED_CLIENTS):
        t = threading.Thread(target=run_worker_and_log, args=(i,), daemon=True)
        t.start()


@app.post("/api/simulation/start")
async def start_simulation(params: SimulationParams, background_tasks: BackgroundTasks) -> Dict[str, str]:
    """Trigger the federation process from the React dashboard."""
    global current_noise_multiplier
    current_noise_multiplier = params.noise_multiplier
    
    # Reset Quorum and start background orchestration if not already running
    manager.quorum_event.clear()
    LOG_BUFFER.clear()
    
    # Spin up 3 background processes
    background_tasks.add_task(spawn_clients, params.noise_multiplier)
    
    return {"status": "Simulation starting", "noise_multiplier": str(params.noise_multiplier)}
