"""FedNet — Local FedAvg Proof-of-Concept Simulator.

This script orchestrates a complete Federated Averaging simulation
**without any networking layer**, validating the mathematical correctness
of the aggregation pipeline before distributed deployment.

Simulation Parameters
---------------------
+-------------------+-------+
| Clients           | 3     |
| Communication Rds | 5     |
| Local Epochs / Rd | 1     |
| Batch Size        | 64    |
| Learning Rate (η) | 0.01  |
+-------------------+-------+

Expected Behaviour
------------------
Accuracy should climb from near-random (~10 %) after Round 0 to
≥ 90 % by Round 5, confirming that FedAvg correctly aggregates
knowledge learned independently by each client.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Dict, List

import torch

# ---- FedNet core imports ---------------------------------------------------
sys.path.insert(0, ".")  # ensure project root is on PYTHONPATH

from core.aggregator import federated_average
from core.data_loader import get_federated_dataloaders, get_test_dataloader
from core.evaluator import GlobalEvaluator
from core.model import SimpleCNN
from core.trainer import LocalTrainer

# ---- Logging configuration -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger: logging.Logger = logging.getLogger("FedNet.simulate")

# ---- Simulation hyper-parameters -------------------------------------------
NUM_CLIENTS: int = 3
NUM_ROUNDS: int = 5
LOCAL_EPOCHS: int = 1
BATCH_SIZE: int = 64
LEARNING_RATE: float = 0.01


def main() -> None:
    """Execute the FedAvg proof-of-concept simulation."""

    # ================================================================== #
    #  1. INITIALISATION                                                  #
    # ================================================================== #
    logger.info("=" * 60)
    logger.info("FedNet — Local FedAvg PoC Simulator")
    logger.info("=" * 60)
    logger.info(
        "Config: %d clients | %d rounds | %d local epoch(s) | "
        "batch=%d | lr=%.4f",
        NUM_CLIENTS,
        NUM_ROUNDS,
        LOCAL_EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
    )

    # Global model (server-side)
    global_model: SimpleCNN = SimpleCNN()
    logger.info(
        "Global model initialised — %d trainable parameters",
        global_model.count_parameters(),
    )

    # Client data shards (IID)
    client_loaders: List[torch.utils.data.DataLoader] = (
        get_federated_dataloaders(
            num_clients=NUM_CLIENTS,
            batch_size=BATCH_SIZE,
        )
    )
    logger.info(
        "Data sharding complete — %d samples / client",
        len(client_loaders[0].dataset),  # type: ignore[arg-type]
    )

    # Test loader for global evaluation
    test_loader: torch.utils.data.DataLoader = get_test_dataloader(
        batch_size=256,
    )

    # Evaluator (reused across rounds)
    evaluator: GlobalEvaluator = GlobalEvaluator(global_model, test_loader)

    # ================================================================== #
    #  2. PRE-TRAINING BASELINE                                           #
    # ================================================================== #
    accuracy_0, loss_0 = evaluator.evaluate()
    logger.info(
        "Round 0 (untrained) — Accuracy: %.2f%% | Loss: %.4f",
        accuracy_0 * 100,
        loss_0,
    )

    # Store results for the summary table
    results: List[Dict[str, float]] = [
        {"round": 0, "accuracy": accuracy_0, "loss": loss_0}
    ]

    # ================================================================== #
    #  3. FEDERATED TRAINING LOOP                                         #
    # ================================================================== #
    for rnd in range(1, NUM_ROUNDS + 1):
        round_start: float = time.time()
        logger.info("-" * 60)
        logger.info("Communication Round %d / %d", rnd, NUM_ROUNDS)
        logger.info("-" * 60)

        # -- 3a. Local training on each client ---------------------------
        client_weights: List[Dict[str, torch.Tensor]] = []

        for client_id, loader in enumerate(client_loaders):
            logger.info("  Client %d: training…", client_id)
            trainer: LocalTrainer = LocalTrainer(
                model=global_model,
                dataloader=loader,
                lr=LEARNING_RATE,
                epochs=LOCAL_EPOCHS,
            )
            updated_state: Dict[str, torch.Tensor] = trainer.train()
            client_weights.append(updated_state)

        # -- 3b. Federated Averaging -------------------------------------
        averaged_state: Dict[str, torch.Tensor] = federated_average(
            client_weights
        )
        global_model.load_state_dict(averaged_state)
        logger.info("  Server: aggregated %d client updates", NUM_CLIENTS)

        # -- 3c. Global evaluation ---------------------------------------
        accuracy, avg_loss = evaluator.evaluate()
        elapsed: float = time.time() - round_start

        logger.info(
            "  Round %d complete — Accuracy: %.2f%% | Loss: %.4f | "
            "Time: %.1fs",
            rnd,
            accuracy * 100,
            avg_loss,
            elapsed,
        )

        results.append(
            {"round": rnd, "accuracy": accuracy, "loss": avg_loss}
        )

    # ================================================================== #
    #  4. SUMMARY                                                         #
    # ================================================================== #
    print("\n" + "=" * 60)
    print("           FedNet PoC — Results Summary")
    print("=" * 60)
    print(f"{'Round':>7} {'Accuracy':>12} {'Loss':>12}")
    print("-" * 35)
    for entry in results:
        print(
            f"{int(entry['round']):>7} "
            f"{entry['accuracy'] * 100:>11.2f}% "
            f"{entry['loss']:>12.4f}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
