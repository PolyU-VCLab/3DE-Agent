"""OPSD Refiner inference engine with epsilon-equivalent weighting."""
from __future__ import annotations

from seva.removal_opsd_v3_onpolicy_gtx0_epsweight_engine import (
    RemovalOPSDV3OnPolicyGTx0EpsWeightEngine,
)


class RemovalOPSDV2AllGTx0EpsWeightEngine(RemovalOPSDV3OnPolicyGTx0EpsWeightEngine):
    """Inference-only OPSD Refiner engine."""

    def __init__(self, opsd_loss_weighting: str = "eps", **kwargs):
        if opsd_loss_weighting != "eps":
            raise ValueError("OPSD Refiner expects epsilon-equivalent weighting ('eps')")
        super().__init__(**kwargs)
