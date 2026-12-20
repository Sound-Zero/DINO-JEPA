"""Model & MPC package for Adroit-DINO-JEPA v5."""
from .jepa_adroit import (
    AdroitDINOJEPA,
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
    effective_rank,
)
from .mpc_controller import AdroitJEPAMPCController, MPCConfig

__all__ = [
    "AdroitDINOJEPA",
    "DINOv2DualViewEncoder",
    "SpatialSoftmax2D",
    "SpatialGridProjector",
    "MultiHorizonJEPAPredictor",
    "FlowMatchingPolicyDiT",
    "LatentCriticsAndAuxHeads",
    "effective_rank",
    "EppsPulleySIGReg",
    "SADLLoss",
    "compute_flow_matching_loss",
    "compute_total_loss",
    "AdroitJEPAMPCController",
    "MPCConfig",
]
