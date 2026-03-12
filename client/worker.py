"""FedNet Client — Async WebSocket Worker.

This script simulates a single edge device participating in a Federated
Learning round.  It connects to the central FastAPI orchestrator via
WebSockets, waits for the global model payload, trains it locally, and
transmits the updated weights back.

Usage
-----
Run multiple instances concurrently from the project root:
    python client/worker.py --client-id 0
    python client/worker.py --client-id 1
    python client/worker.py --client-id 2
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import sys
from typing import Dict

import torch
import websockets
from websockets.exceptions import ConnectionClosed

# ---- FedNet core imports ---------------------------------------------------
sys.path.insert(0, ".")  # ensure project root is on PYTHONPATH

from core.data_loader import get_federated_dataloaders
from core.model import SimpleCNN
from core.privacy import apply_gaussian_noise
from core.trainer import LocalTrainer

# ---- Logging & Config ------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
SERVER_URI = "ws://localhost:8000/ws/federate"

NUM_TOTAL_CLIENTS = 3
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.01


# ---- Utility serialization functions ---------------------------------------
def serialize_state_dict(state_dict: Dict[str, torch.Tensor]) -> bytes:
    """Serialize a PyTorch state_dict straight to bytes."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def deserialize_state_dict(payload: bytes) -> Dict[str, torch.Tensor]:
    """Deserialize bytes back into a CPU-mapped PyTorch state_dict."""
    buf = io.BytesIO(payload)
    return torch.load(buf, map_location="cpu", weights_only=True)


async def run_client(client_id: int, noise_multiplier: float) -> None:
    """Connect to the server and process federation rounds in a loop."""
    logger = logging.getLogger(f"FedNet.client.{client_id}")

    # 1. Acquire Local Data Shard
    logger.info("Initializing local data shard...")
    all_loaders = get_federated_dataloaders(
        num_clients=NUM_TOTAL_CLIENTS, batch_size=BATCH_SIZE
    )
    my_loader = all_loaders[client_id]
    logger.info("Shard loaded: %d samples.", len(my_loader.dataset))

    local_model = SimpleCNN()

    # 2. Connect to Server
    logger.info("Connecting to aggregator at %s...", SERVER_URI)
    try:
        async with websockets.connect(SERVER_URI, max_size=None) as ws:
            logger.info("Connection established. Waiting for global model...")

            # 3. Endless round loop (server breaks it by closing ws or sending "DONE")
            round_num = 1
            while True:
                # Await binary payload down from the server
                try:
                    server_payload = await ws.recv()
                except ConnectionClosed:
                    logger.info("Server closed the connection.")
                    break

                if not isinstance(server_payload, bytes):
                    logger.error("Received non-binary data from server: %r", server_payload)
                    continue
                
                if server_payload == b"DONE":
                    logger.info("Federation completed cleanly. Exiting.")
                    break

                logger.info("Round %d | Received global model bytes (%d bytes)", round_num, len(server_payload))

                # Deserialize and load
                global_sd = deserialize_state_dict(server_payload)
                local_model.load_state_dict(global_sd)

                # Local Training
                logger.info("Round %d | Starting local SGD (%d epoch)...", round_num, LOCAL_EPOCHS)
                trainer = LocalTrainer(
                    model=local_model,
                    dataloader=my_loader,
                    lr=LEARNING_RATE,
                    epochs=LOCAL_EPOCHS,
                )
                loop = asyncio.get_event_loop()
                # Run synchronous training in a thread to keep the asyncio event loop free to answer Server Pings
                updated_sd = await loop.run_in_executor(None, trainer.train)

                # DP Noise Injection
                logger.info(
                    "Round %d | Applying DP Gaussian noise (σ=%.4f)...",
                    round_num,
                    noise_multiplier,
                )
                noisy_sd = await loop.run_in_executor(
                    None, 
                    apply_gaussian_noise, 
                    updated_sd, 
                    noise_multiplier
                )

                # Serialize and send back
                logger.info("Round %d | Finished. Transmitting updates.", round_num)
                client_bytes = serialize_state_dict(noisy_sd)
                await ws.send(client_bytes)
                
                round_num += 1

    except Exception as e:
        logger.error("Client encountered a fatal error: %s", e)


def main() -> None:
    parser = argparse.ArgumentParser(description="FedNet Edge Worker")
    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
        help=f"Integer client ID (0 to {NUM_TOTAL_CLIENTS-1})",
    )
    parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=0.001,
        help="Standard deviation of DP Gaussian noise applied before transmission. "
             "Defaults to 0.001.",
    )
    args = parser.parse_args()

    if args.client_id < 0 or args.client_id >= NUM_TOTAL_CLIENTS:
        sys.exit(f"Error: --client-id must be between 0 and {NUM_TOTAL_CLIENTS-1}")

    try:
        asyncio.run(run_client(args.client_id, args.noise_multiplier))
    except KeyboardInterrupt:
        print("\nClient terminated by user.")


if __name__ == "__main__":
    main()
