"""Inference-only base engine for 3DE-Agent Multi-View Refiner."""
from __future__ import annotations


from seva.removal_opsd_baseline_engine import RemovalOPSDBaselineEngine


class RemovalOPSDV3OnPolicyGTx0EpsWeightEngine(RemovalOPSDBaselineEngine):
    """Inference-only OPSD Refiner engine base class."""

    def __init__(self, **kwargs):
        # Inference uses only the distilled student Refiner; no teacher is loaded.
        kwargs.pop("load_teacher", None)
        super().__init__(load_teacher=False, **kwargs)
        self.automatic_optimization = False

    def on_fit_start(self):
        raise NotImplementedError("Inference-only release; training is not included.")

    def training_step(self, batch, batch_idx):
        raise NotImplementedError("Inference-only release; training is not included.")
