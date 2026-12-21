"""Model & MPC package for Adroit-Pen DINO-JEPA v5 (24-DoF Shadow Hand In-Hand Pen Spinning)."""
from .jepa_pen import (
    AdroitPenDINOJEPA,
    DINOv2DualViewEncoder,
    FlowMatchingPolicyDiT,
    LatentCriticsAndAuxHeads,
    MultiHorizonJEPAPredictor,
    SpatialGridProjector,
    SpatialSoftmax2D,
)
from .losses import (
    EppsPulleySIGReg,
    SADLLoss,
    compute_flow_matching_loss,
    compute_total_loss,
    compute_vicreg_loss,
    effective_rank,
)
from .mpc_controller import AdroitPenJEPAMPCController, MPCConfig, PenJEPAMPC

__all__ = [
    "AdroitPenDINOJEPA",
    "DINOv2DualViewEncoder",
    "SpatialSoftmax2D",
    "SpatialGridProjector",
    "MultiHorizonJEPAPredictor",
    "FlowMatchingPolicyDiT",
    "LatentCriticsAndAuxHeads",
    "effective_rank",
    "EppsPulleySIGReg",
    "SADLLoss",
    "compute_vicreg_loss",
    "compute_flow_matching_loss",
    "compute_total_loss",
    "PenJEPAMPC",
    "AdroitPenJEPAMPCController",
    "MPCConfig",
]
