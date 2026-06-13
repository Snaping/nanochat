"""
Abstract base class for model variants.

Provides a common interface for future model architectures (MoE, RetNet, etc.)
while keeping the current GPT implementation simple.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

import torch
import torch.nn as nn


class BaseModel(ABC):
    """
    Abstract base class that all model variants should implement.

    This provides a common interface for:
    - Weight initialization
    - Parameter counting
    - Optimizer setup
    - Forward pass
    """

    @abstractmethod
    def init_weights(self):
        """Initialize all model parameters."""
        ...

    @abstractmethod
    def num_scaling_params(self) -> Dict[str, int]:
        """Return detailed parameter counts for scaling law analysis."""
        ...

    @abstractmethod
    def estimate_flops(self) -> int:
        """Return estimated FLOPs per token (forward + backward)."""
        ...

    @abstractmethod
    def setup_optimizer(self, **kwargs):
        """Create and return the optimizer with appropriate parameter groups."""
        ...

    @abstractmethod
    def forward(self, idx, targets=None, **kwargs):
        """Forward pass. Returns loss if targets provided, logits otherwise."""
        ...

    def get_device(self) -> torch.device:
        """Return the device of the model parameters."""
        return next(self.parameters()).device
