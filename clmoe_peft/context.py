from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

import torch

# Stores per-batch task gates used by CLMoE layers. Shape: [batch, expert_num].
CLMOE_CONTEXT: ContextVar[Optional[torch.Tensor]] = ContextVar("CLMOE_CONTEXT", default=None)
