from torch import nn


class TrajectoryModel(nn.Module):
    """Dimensions shared by the trajectory modules."""

    def __init__(self, state_dim, act_dim, max_length):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.max_length = max_length
