from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .context import CLMOE_CONTEXT


class TaskRouterWrapper(nn.Module):
    """Wraps a model and injects per-task gates into the CLMoE context."""

    def __init__(self, model: nn.Module, num_tasks: int, expert_num: int, task_embedding_dim: int = 32):
        super().__init__()
        self.model = model
        self.num_tasks = num_tasks
        self.expert_num = expert_num
        self.task_embedding = nn.Embedding(num_tasks, expert_num)

    def forward(self, *args, task_ids: Optional[torch.Tensor] = None, **kwargs):
        token = None
        if task_ids is not None:
            task_ids = task_ids.to(self.task_embedding.weight.device)
            task_gate = torch.softmax(self.task_embedding(task_ids), dim=-1)
            token = CLMOE_CONTEXT.set(task_gate)
        try:
            return self.model(*args, **kwargs)
        finally:
            if token is not None:
                CLMOE_CONTEXT.reset(token)

    def generate(self, *args, task_ids: Optional[torch.Tensor] = None, **kwargs):
        """Generate method that injects task gates before calling the model's generate."""
        token = None
        if task_ids is not None:
            task_ids = task_ids.to(self.task_embedding.weight.device)
            task_gate = torch.softmax(self.task_embedding(task_ids), dim=-1)
            token = CLMOE_CONTEXT.set(task_gate)
        try:
            return self.model.generate(*args, **kwargs)
        finally:
            if token is not None:
                CLMOE_CONTEXT.reset(token)

    def save_pretrained(self, *args, **kwargs):  # pragma: no cover - simple delegation
        return self.model.save_pretrained(*args, **kwargs)

    def push_to_hub(self, *args, **kwargs):  # pragma: no cover - simple delegation
        return self.model.push_to_hub(*args, **kwargs)

    def gradient_checkpointing_enable(self, *args, **kwargs):  # pragma: no cover - simple delegation
        """Enable gradient checkpointing on the wrapped model."""
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            return self.model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self, *args, **kwargs):  # pragma: no cover - simple delegation
        """Disable gradient checkpointing on the wrapped model."""
        if hasattr(self.model, 'gradient_checkpointing_disable'):
            return self.model.gradient_checkpointing_disable(*args, **kwargs)
