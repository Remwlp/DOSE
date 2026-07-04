from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import re

import torch
import torch.nn as nn
from peft.tuners.lora import (
    LoraConfig,
    LoraLayer,
    LoraModel,
)
from transformers.pytorch_utils import Conv1D

DEFAULT_TASK_FAMILIES: Tuple[str, ...] = (
    "sarcasm_detection",
    "sarcasm_mechanism",
    "sarcasm_dominant_modality",
    "sarcasm_explanation",
    "sarcasm_intent",
    "sarcasm_object"
)

DEFAULT_FAMILY_POLICIES: Dict[str, Dict[str, float]] = {
    "sarcasm_detection": {"shared_weight": 1, "private_weight": 1},
    "sarcasm_mechanism": {"shared_weight": 1, "private_weight": 1},
    "sarcasm_dominant_modality": {"shared_weight": 1, "private_weight": 1},
    "sarcasm_explanation": {"shared_weight": 1, "private_weight": 1},
    "sarcasm_intent": {"shared_weight": 1, "private_weight": 1},
    "sarcasm_object": {"shared_weight": 1, "private_weight": 1},
}

OSMOE_GATE_CONTEXT: ContextVar[Optional[torch.Tensor]] = ContextVar("OSMOE_GATE", default=None)
OSMOE_FAMILY_CONTEXT: ContextVar[Optional[torch.Tensor]] = ContextVar("OSMOE_FAMILY", default=None)
OSMOE_ORTH_CONTEXT: ContextVar[Optional[torch.Tensor]] = ContextVar("OSMOE_ORTH", default=None)


# had to adapt it for `lora_only` to work
TRAINABLE_KEYWORDS = ("lora_", "dual_blocks", "task_embedding", "family_policy_table")


def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if any(keyword in n for keyword in TRAINABLE_KEYWORDS):
            p.requires_grad = True
        else:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError
@dataclass
class OSMoELoraConfig(LoraConfig):
    expert_num: int = field(default=4)
    router_dropout: float = field(default=0.0)
    global_router_weight: float = field(default=0.5)
    shared_rank: int = field(default=8)
    private_rank: int = field(default=8)
    orthogonal_reg_weight: float = field(default=1e-3)
    task_families: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_TASK_FAMILIES)
    family_policies: Dict[str, Dict[str, float]] = field(default_factory=lambda: DEFAULT_FAMILY_POLICIES)
    layer_indices: Optional[Tuple[int, ...]] = field(default=None)


class DualProjectionExpert(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        shared_rank: int,
        private_rank: int,
    ) -> None:
        super().__init__()
        self.shared_rank = shared_rank
        self.private_rank = private_rank
        self.shared_A = nn.Linear(in_features, shared_rank, bias=False) if shared_rank > 0 else None
        self.shared_B = nn.Linear(shared_rank, out_features, bias=False) if shared_rank > 0 else None
        self.private_A = nn.Linear(in_features, private_rank, bias=False) if private_rank > 0 else None
        self.private_B = nn.Linear(private_rank, out_features, bias=False) if private_rank > 0 else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.shared_A is not None:
            nn.init.kaiming_uniform_(self.shared_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.shared_B.weight)
        if self.private_A is not None:
            nn.init.kaiming_uniform_(self.private_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.private_B.weight)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shared_out = torch.zeros_like(x) if self.shared_A is None else self.shared_B(self.shared_A(x))
        private_out = torch.zeros_like(x) if self.private_A is None else self.private_B(self.private_A(x))
        return shared_out, private_out

    def orthogonality_loss(self) -> torch.Tensor:
        if self.shared_B is None or self.private_B is None:
            params = list(self.parameters())
            device = params[0].device if params else torch.device("cpu")
            return torch.tensor(0.0, device=device)
        prod = torch.matmul(self.shared_B.weight.transpose(0, 1), self.private_B.weight)
        return torch.norm(prod, p="fro") ** 2


class DualProjectionExpertBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        shared_rank: int,
        private_rank: int,
        expert_num: int,
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleList([
            DualProjectionExpert(in_features, out_features, shared_rank, private_rank)
            for _ in range(expert_num)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        shared, private = [], []
        for expert in self.experts:
            s, p = expert(x)
            shared.append(s)
            private.append(p)
        return shared, private

    def orthogonality_loss(self) -> torch.Tensor:
        losses = [expert.orthogonality_loss() for expert in self.experts]
        if not losses:
            device = next(self.parameters(), torch.tensor(0.0)).device  # type: ignore[arg-type]
            return torch.tensor(0.0, device=device)
        total = losses[0]
        for extra in losses[1:]:
            total = total + extra
        return total


def _accumulate_orth_loss(value: torch.Tensor) -> None:
    current = OSMOE_ORTH_CONTEXT.get()
    OSMOE_ORTH_CONTEXT.set(value if current is None else current + value)


class OSMoELoraLinear(nn.Module, LoraLayer):
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        config: OSMoELoraConfig,
    ) -> None:
        super().__init__()
        LoraLayer.__init__(self, base_layer)
        self.fan_in_fan_out = config.fan_in_fan_out
        self.expert_num = config.expert_num
        self.global_router_weight = config.global_router_weight
        self.router_dropout = nn.Dropout(config.router_dropout) if config.router_dropout > 0 else nn.Identity()
        self.shared_rank = config.shared_rank
        self.private_rank = config.private_rank
        self.orthogonal_reg_weight = config.orthogonal_reg_weight
        self.task_family_to_id = {name: idx for idx, name in enumerate(config.task_families)}
        # 改为可学习参数：初始化为1.0，训练时自动学习最优权重
        # Shape: [num_families, 2]，第一列是shared_weight，第二列是private_weight
        initial_table = torch.ones(len(config.task_families), 2)
        # 如果提供了初始权重，使用它们作为初始值
        for family, weights in config.family_policies.items():
            idx = self.task_family_to_id.get(family)
            if idx is None:
                continue
            initial_table[idx, 0] = weights.get("shared_weight", 1.0)
            initial_table[idx, 1] = weights.get("private_weight", 1.0)
        # 将family_policy_table改为可学习的nn.Parameter
        self.family_policy_table = nn.Parameter(initial_table, requires_grad=True)
        self.dual_blocks = nn.ModuleDict()
        self.shared_scaling: Dict[str, float] = {}
        self.private_scaling: Dict[str, float] = {}
        # Initialize lora_router before update_layer to avoid AttributeError during set_adapter call
        self.lora_router = nn.ModuleDict()
        # Initialize _active_adapter to None before first set_adapter call
        self._active_adapter = None
        self.update_layer(
            adapter_name,
            config.shared_rank + config.private_rank,
            config.lora_alpha,
            config.lora_dropout,
            config.init_lora_weights,
            getattr(config, "use_rslora", False),
            getattr(config, "use_dora", False),
        )
        self.lora_router[adapter_name] = nn.Linear(self.in_features, self.expert_num, bias=False)
        self.set_adapter(adapter_name)

    def update_layer(
        self,
        adapter_name,
        r,
        lora_alpha,
        lora_dropout,
        init_lora_weights,
        use_rslora,
        use_dora,
    ) -> None:
        super().update_layer(
            adapter_name,
            max(r, 1),
            lora_alpha,
            lora_dropout,
            init_lora_weights=False,
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
        self.dual_blocks[adapter_name] = DualProjectionExpertBlock(
            self.in_features,
            self.out_features,
            self.shared_rank,
            self.private_rank,
            self.expert_num,
        )
        self.shared_scaling[adapter_name] = lora_alpha / max(self.shared_rank, 1)
        self.private_scaling[adapter_name] = lora_alpha / max(self.private_rank, 1)

    def reset_lora_parameters(self, adapter_name, init_lora_weights: bool | str = True) -> None:
        if not init_lora_weights:
            return
        block = self.dual_blocks[adapter_name]
        for expert in block.experts:
            expert.reset_parameters()

    def set_adapter(self, adapter_names: str | List[str]) -> None:
        """Set the active adapter(s).
        
        This method follows PEFT's LoraLayer.set_adapter pattern to ensure
        correct adapter activation during both training and inference.
        
        Args:
            adapter_names: Name(s) of the adapter(s) to activate.
        """
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        
        # Set gradients for dual_blocks
        for key, block in self.dual_blocks.items():
            if key in adapter_names:
                for param in block.parameters():
                    param.requires_grad_(True)
            else:
                for param in block.parameters():
                    param.requires_grad_(False)
        
        # Set gradients for lora_router
        for key, router in self.lora_router.items():
            if key in adapter_names:
                for param in router.parameters():
                    param.requires_grad_(True)
            else:
                for param in router.parameters():
                    param.requires_grad_(False)
        
        # Store the active adapter(s)
        self._active_adapter = adapter_names

    def _resolve_task_gate(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        task_gate = OSMOE_GATE_CONTEXT.get()
        if task_gate is None:
            return None
        if x.dim() == 3:
            bsz, seq, _ = x.shape
            task_gate = task_gate[:, None, :].expand(bsz, seq, -1)
        elif x.dim() == 2:
            total = x.shape[0]
            bsz = task_gate.shape[0]
            repeat = total // max(bsz, 1)
            task_gate = task_gate.repeat_interleave(repeat, dim=0)
        return task_gate

    def _resolve_family_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        families = OSMOE_FAMILY_CONTEXT.get()
        if families is None:
            shared = torch.ones_like(x[..., 0:1])
            private = torch.ones_like(x[..., 0:1])
            return shared, private
        
        # 使用 softplus 激活确保权重为正
        # softplus(x) = log(1 + exp(x))，对于x=0附近，softplus(0) ≈ 0.693
        # 因此初始化为1会得到 softplus(1) ≈ 1.313
        policy_table_positive = torch.nn.functional.softplus(self.family_policy_table)
        
        if x.dim() == 3:
            bsz, seq, _ = x.shape
            fam = families[:, None].expand(bsz, seq).long()
            shared = policy_table_positive[fam, 0].unsqueeze(-1)
            private = policy_table_positive[fam, 1].unsqueeze(-1)
            return shared, private
        total = x.shape[0]
        repeat = total // max(families.shape[0], 1)
        fam = families.repeat_interleave(max(repeat, 1)).long()
        shared = policy_table_positive[fam, 0].unsqueeze(-1)
        private = policy_table_positive[fam, 1].unsqueeze(-1)
        return shared, private

    def _current_adapter(self) -> Optional[str]:
        """Get the currently active adapter name.
        
        Returns the first adapter if multiple adapters are active.
        Checks _active_adapter attribute set by set_adapter() method.
        """
        # First check the _active_adapter attribute set by our set_adapter method
        active = getattr(self, "_active_adapter", None)
        if active is not None:
            if isinstance(active, (list, tuple)):
                return active[0] if active else None
            if isinstance(active, str):
                return active
        
        # Fallback to other possible attribute names for compatibility
        adapters = getattr(self, "active_adapters", None)
        if isinstance(adapters, (list, tuple)) and adapters:
            return adapters[0]
        if isinstance(adapters, str):
            return adapters
        
        active = getattr(self, "active_adapter", None)
        if isinstance(active, (list, tuple)):
            return active[0] if active else None
        return active

    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        adapter = self._current_adapter()
        if adapter is None or self.disable_adapters or adapter not in self.dual_blocks:
            return self.base_layer(x, **kwargs)
        result = self.base_layer(x, **kwargs)
        task_gate = self._resolve_task_gate(x)
        if task_gate is None:
            task_gate = torch.zeros(*result.shape[:-1], self.expert_num, device=result.device)
            task_gate[..., 0] = 1.0
        router_input = self.router_dropout(x)
        router_logits = self.lora_router[adapter](router_input)
        local_gate = torch.softmax(router_logits, dim=-1)
        gate = self.global_router_weight * local_gate + (1 - self.global_router_weight) * task_gate
        shared_weight, private_weight = self._resolve_family_weights(x)
        shared_weight = shared_weight.to(result.dtype)
        private_weight = private_weight.to(result.dtype)
        shared_outputs, private_outputs = self.dual_blocks[adapter](x.to(result.dtype))
        merged = torch.zeros_like(result)
        for idx in range(self.expert_num):
            shared_term = shared_outputs[idx] * shared_weight * self.shared_scaling[adapter]
            private_term = private_outputs[idx] * private_weight * self.private_scaling[adapter]
            merged = merged + (shared_term + private_term) * gate[..., idx : idx + 1]
        if self.orthogonal_reg_weight > 0:
            penalty = self.dual_blocks[adapter].orthogonality_loss()
            _accumulate_orth_loss(penalty * self.orthogonal_reg_weight)
        return (result + merged).to(previous_dtype)


class OSMoELoraModel(LoraModel):
    def __init__(self, model: nn.Module, config, adapter_name: str):
        nn.Module.__init__(self)
        self.model = model
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])
        self.set_adapter(adapter_name)

    @staticmethod
    def _extract_layer_index(module_name: str) -> Optional[int]:
        match = re.search(r"\.layers\.(\d+)\.", module_name)
        if match is None:
            return None
        return int(match.group(1))

    def add_adapter(self, adapter_name: str, config: Optional[OSMoELoraConfig] = None) -> None:
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_lora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if getattr(self.model, "active_adapter", None) is None:
            self.set_adapter(adapter_name)


    def _prepare_lora_config(self, peft_config: OSMoELoraConfig, model_config):
        if peft_config.target_modules is None:
            raise ValueError("target_modules must be provided for OSMoE LoRA")
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def _get_submodules(self, model, key):
        parent = model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = model.get_submodule(key)
        return parent, target, target_name
    
    def _find_and_replace(self, adapter_name: str) -> None:
        config: OSMoELoraConfig = self.peft_config[adapter_name]
        is_target_in_model = False
        allowed_layers = config.layer_indices
        for key, module in list(self.model.named_modules())[::-1]:
            if not self._check_target_module_exists(config, key):
                continue
            if allowed_layers is not None:
                layer_idx = self._extract_layer_index(key)
                if layer_idx is None or layer_idx not in allowed_layers:
                    continue
            parent, target, target_name = self._get_submodules(self.model, key)
            is_target_in_model = True
            if isinstance(target, LoraLayer):
                target.update_layer(
                    adapter_name,
                    config.shared_rank + config.private_rank,
                    config.lora_alpha,
                    config.lora_dropout,
                    config.init_lora_weights,
                    getattr(config, "use_rslora", False),
                    getattr(config, "use_dora", False),
                )
            else:
                new_module = self._create_osmoe_module(config, adapter_name, target)
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_in_model:
            raise ValueError("Target modules not found in base model")

    def _create_osmoe_module(self, config: OSMoELoraConfig, adapter_name: str, target: nn.Module) -> nn.Module:
        if isinstance(target, torch.nn.Linear):
            return OSMoELoraLinear(target, adapter_name, config)
        if isinstance(target, Conv1D):
            module = OSMoELoraLinear(target, adapter_name, config)
            module.is_target_conv_1d_layer = True
            return module
        raise ValueError(f"Unsupported target module {target}")

    def forward(self, *args, **kwargs):  # type: ignore[override]
        token = OSMOE_ORTH_CONTEXT.set(None)
        try:
            outputs = self.model(*args, **kwargs)
        finally:
            orth_loss = OSMOE_ORTH_CONTEXT.get()
            OSMOE_ORTH_CONTEXT.reset(token)
        if orth_loss is not None:
            if hasattr(outputs, "loss") and outputs.loss is not None:
                outputs.loss = outputs.loss + orth_loss
                setattr(outputs, "orthogonality_loss", orth_loss.detach())
                return outputs
            if isinstance(outputs, dict):
                outputs = dict(outputs)
                outputs["orthogonality_loss"] = orth_loss
                return outputs
        return outputs


class DOSETaskRouterWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_tasks: int,
        expert_num: int,
        task_families: Sequence[str] = DEFAULT_TASK_FAMILIES,
        task_family_map: Optional[Dict[int, str]] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.task_embedding = nn.Embedding(num_tasks, expert_num)
        self.task_families = {name: idx for idx, name in enumerate(task_families)}
        self.task_family_map = task_family_map or {}

    def _resolve_families(self, task_ids: torch.Tensor) -> torch.Tensor:
        families = torch.zeros_like(task_ids)
        if not self.task_family_map:
            return families
        for idx, task_id in enumerate(task_ids.tolist()):
            family_name = self.task_family_map.get(task_id)
            if family_name is None:
                continue
            families[idx] = self.task_families.get(family_name, 0)
        return families

    def forward(self, *args, task_ids: Optional[torch.Tensor] = None, **kwargs):
        gate_token = None
        family_token = None
        if task_ids is not None:
            task_ids = task_ids.to(self.task_embedding.weight.device)
            task_gate = torch.softmax(self.task_embedding(task_ids), dim=-1)
            gate_token = OSMOE_GATE_CONTEXT.set(task_gate)
            families = self._resolve_families(task_ids)
            family_token = OSMOE_FAMILY_CONTEXT.set(families.to(task_ids.device))
        try:
            return self.model(*args, **kwargs)
        finally:
            if gate_token is not None:
                OSMOE_GATE_CONTEXT.reset(gate_token)
            if family_token is not None:
                OSMOE_FAMILY_CONTEXT.reset(family_token)

    def generate(self, *args, task_ids: Optional[torch.Tensor] = None, **kwargs):
        gate_token = None
        family_token = None
        if task_ids is not None:
            task_ids = task_ids.to(self.task_embedding.weight.device)
            task_gate = torch.softmax(self.task_embedding(task_ids), dim=-1)
            gate_token = OSMOE_GATE_CONTEXT.set(task_gate)
            families = self._resolve_families(task_ids)
            family_token = OSMOE_FAMILY_CONTEXT.set(families.to(task_ids.device))
        try:
            if hasattr(self.model, "generate"):
                return self.model.generate(*args, **kwargs)
            raise AttributeError("Underlying model does not implement generate().")
        finally:
            if gate_token is not None:
                OSMOE_GATE_CONTEXT.reset(gate_token)
            if family_token is not None:
                OSMOE_FAMILY_CONTEXT.reset(family_token)
