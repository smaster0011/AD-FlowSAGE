from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ADFlowSAGEV2TorchConfig:
    input_dim: int
    hidden_dim: int = 32
    encoder_type: str = "linear"
    topk_per_source: int = 25
    route: str = "AD_FLOWSAGE_V2_JOINT_FULL"
    default_prior: str = "NO_PRIOR"
    use_flow: bool = True
    use_attention: bool = True
    use_augmentation: bool = True
    use_refinement: bool = True
    direction_loss_weight: float = 0.5
    consistency_weight: float = 0.0
    b_flow: float = 0.0
    tau_flow: float = 1.0
    attention_dropout: float = 0.0
    refinement_count: int = 1
    attention_heads: int = 1
    self_loops: bool = False
    pair_feature_contract: str = "EMPTY"

    def __post_init__(self):
        if self.consistency_weight != 0.0:
            raise ValueError("the frozen formal objective requires consistency_weight=0.0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ADFlowSAGEV2TorchConfig":
        return cls(**data)
