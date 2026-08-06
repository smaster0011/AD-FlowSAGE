from adflowsage.config import ADFlowSAGEV2TorchConfig
def test_frozen_direction_weight(): assert ADFlowSAGEV2TorchConfig(input_dim=6).direction_loss_weight == 0.5
