from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from peft.tuners.lora import (
    LoraConfig,
    LoraLayer,
    LoraModel,
    Linear4bit,
    Linear8bitLt,
)
from transformers.pytorch_utils import Conv1D

try:
    from peft.import_utils import is_bnb_4bit_available, is_bnb_available
except ImportError:  # backwards compatibility across peft versions
    from peft.utils import is_bnb_4bit_available, is_bnb_available

if is_bnb_available():  # pragma: no cover
    import bitsandbytes as bnb


TRAINABLE_KEYWORD = "lora_"


def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for name, param in model.named_parameters():
        if TRAINABLE_KEYWORD in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    if bias == "none":
        return
    if bias == "all":
        for name, param in model.named_parameters():
            if "bias" in name:
                param.requires_grad = True
        return
    if bias == "lora_only":
        for module in model.modules():
            if isinstance(module, LoraLayer) and hasattr(module, "bias") and module.bias is not None:
                module.bias.requires_grad = True
        return
    raise NotImplementedError(f"Unsupported bias mode: {bias}")


@dataclass
class SimpleMoELoraConfig(LoraConfig):
    """Config for a minimal Mixture-of-LoRA baseline.

    Each target module hosts `expert_num` independent LoRA adapters. A lightweight
    token-wise router combines their outputs via a softmax gate. This removes any
    CL-MoE task routing or dual-projection logic while still exposing a multi-expert
    baseline for ablation experiments.
    """

    expert_num: int = field(default=4)
    router_dropout: float = field(default=0.0)
    layer_indices: Optional[tuple[int, ...]] = field(default=None)


class SimpleMoELoraModel(LoraModel):
    def __init__(self, model: nn.Module, config, adapter_name: str):
        nn.Module.__init__(self)
        self.model = model
        # Don't override forward - let it be handled by nn.Module correctly
        # self.forward = self.model.forward  # REMOVED: causes dimension issues
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])
        self.set_adapter(adapter_name)
    
    def forward(self, *args, **kwargs):
        """Forward pass that properly delegates to the wrapped model."""
        return self.model(*args, **kwargs)

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_lora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)

    def _prepare_lora_config(self, peft_config, model_config):
        if peft_config.target_modules is None:
            target_map = getattr(peft_config, "target_modules_map", None)
            if target_map is None or model_config.get("model_type") not in target_map:
                raise ValueError("target_modules must be provided for SimpleMoELora")
            peft_config.target_modules = target_map[model_config["model_type"]]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def _get_submodules(self, model, key):
        parent = model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = model.get_submodule(key)
        return parent, target, target_name

    def _find_and_replace(self, adapter_name):
        config = self.peft_config[adapter_name]
        is_target_in_model = False
        for key, _ in list(self.model.named_modules()):
            if not self._check_target_module_exists(config, key):
                continue
            if config.layer_indices is not None:
                layer_idx = self._extract_layer_index(key)
                if layer_idx is not None and layer_idx not in config.layer_indices:
                    continue
            parent, target, target_name = self._get_submodules(self.model, key)
            is_target_in_model = True
            if isinstance(target, LoraLayer):
                target.update_layer(
                    adapter_name,
                    config.r,
                    config.lora_alpha,
                    config.lora_dropout,
                    config.init_lora_weights,
                )
            else:
                new_module = self._create_simple_module(config, adapter_name, target)
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_in_model:
            raise ValueError("Target modules not found in base model")

    def _create_simple_module(self, config, adapter_name, target):
        kwargs = dict(
            r=config.r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            fan_in_fan_out=config.fan_in_fan_out,
            init_lora_weights=config.init_lora_weights,
            expert_num=config.expert_num,
            router_dropout=config.router_dropout,
            use_rslora=getattr(config, "use_rslora", False),
            use_dora=getattr(config, "use_dora", False),
        )
        loaded_in_4bit = getattr(self.model, "is_loaded_in_4bit", False)
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)

        if loaded_in_8bit and is_bnb_available() and isinstance(target, bnb.nn.Linear8bitLt):  # pragma: no cover
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target.state.has_fp16_weights,
                    "memory_efficient_backward": target.state.memory_efficient_backward,
                    "threshold": target.state.threshold,
                    "index": target.index,
                }
            )
            return Linear8bitLt(target, adapter_name, **eightbit_kwargs)
        if loaded_in_4bit and is_bnb_4bit_available() and isinstance(target, bnb.nn.Linear4bit):  # pragma: no cover
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update(
                {
                    "compute_dtype": target.compute_dtype,
                    "compress_statistics": target.weight.compress_statistics,
                    "quant_type": target.weight.quant_type,
                }
            )
            return Linear4bit(target, adapter_name, **fourbit_kwargs)
        if isinstance(target, torch.nn.Linear):
            return SimpleMoELoraLinear(target, adapter_name, **kwargs)
        if isinstance(target, Conv1D):
            kwargs["is_target_conv_1d_layer"] = True
            return SimpleMoELoraLinear(target, adapter_name, **kwargs)
        raise ValueError(f"Unsupported target module {target}")

    @staticmethod
    def _extract_layer_index(module_name: str) -> Optional[int]:
        match = re.search(r"\.layers\.(\d+)\.", module_name)
        if match is None:
            return None
        return int(match.group(1))


class SimpleMoELoraLinear(nn.Module, LoraLayer):
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        init_lora_weights: bool = True,
        expert_num: int = 4,
        router_dropout: float = 0.0,
        is_target_conv_1d_layer: bool = False,
        use_rslora: bool = False,
        use_dora: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        LoraLayer.__init__(self, base_layer)
        self.fan_in_fan_out = fan_in_fan_out
        self.expert_num = expert_num
        self.router_dropout = nn.Dropout(router_dropout) if router_dropout > 0 else nn.Identity()
        self.is_target_conv_1d_layer = is_target_conv_1d_layer
        self._use_rslora = use_rslora
        self._use_dora = use_dora

        if hasattr(self.base_layer, "weight"):
            self.base_layer.weight.requires_grad = False
            if fan_in_fan_out:
                self.base_layer.weight.data = self.base_layer.weight.data.T
        if getattr(self.base_layer, "bias", None) is not None:
            self.base_layer.bias.requires_grad = False

        self.lora_router = nn.ModuleDict({adapter_name: nn.Linear(self.in_features, expert_num, bias=False)})

        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.set_adapter(adapter_name)

    def _current_adapter(self) -> Optional[str]:
        adapters = getattr(self, "active_adapters", None)
        if adapters:
            return adapters[0]
        active = getattr(self, "active_adapter", None)
        if isinstance(active, str):
            return active
        if isinstance(active, (list, tuple)):
            return active[0] if active else None
        return None

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        super().update_layer(
            adapter_name,
            r,
            lora_alpha,
            lora_dropout,
            init_lora_weights=False,
            use_rslora=self._use_rslora,
            use_dora=self._use_dora,
        )
        self.lora_A[adapter_name] = SimpleExpertBlock(self.in_features, r, self.expert_num)
        self.lora_B[adapter_name] = SimpleExpertBlock(r, self.out_features, self.expert_num)
        self.scaling[adapter_name] = lora_alpha / r if r > 0 else 0.0
        if init_lora_weights and r > 0:
            self.reset_lora_parameters(adapter_name, init_lora_weights)

    def reset_lora_parameters(self, adapter_name, init_lora_weights: bool | str = True):
        if not init_lora_weights:
            return
        module_a = self.lora_A[adapter_name]
        module_b = self.lora_B[adapter_name]
        if isinstance(module_a, SimpleExpertBlock) and isinstance(module_b, SimpleExpertBlock):
            for expert in module_a.experts:
                nn.init.kaiming_uniform_(expert.weight, a=math.sqrt(5))
            for expert in module_b.experts:
                nn.init.zeros_(expert.weight)
        else:  # pragma: no cover
            super().reset_lora_parameters(adapter_name, init_lora_weights)

    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        adapter = self._current_adapter()
        
        # Always call base layer first - it knows its own dimensions
        result = self.base_layer(x, **kwargs)
        
        # Only apply LoRA if:
        # 1. Adapter is active
        # 2. Input dimensions match expected (for LoRA computation)
        # 3. LoRA rank > 0
        if adapter is None or self.disable_adapters or adapter not in self.lora_A:
            return result
        
        if self.r[adapter] == 0:
            return result
            
        # Check if input dimensions match what LoRA expects
        # If not, skip LoRA (e.g., vision encoder outputs with different dims)
        if x.shape[-1] != self.in_features:
            return result
        
        # Additional safety check: ensure result has expected output dimension
        if result.shape[-1] != self.out_features:
            return result

        x_lora = x.to(next(self.lora_A[adapter].parameters()).dtype)
        router_logits = self.lora_router[adapter](self.router_dropout(x_lora))
        gate = torch.softmax(router_logits, dim=-1)

        expert_inputs = self.lora_A[adapter](x_lora)
        merged = torch.zeros_like(result, dtype=expert_inputs[0].dtype)
        for idx in range(self.expert_num):
            expert_out = self.lora_B[adapter].experts[idx](expert_inputs[idx])
            merged = merged + expert_out * gate[..., idx : idx + 1]
        result = result + merged * self.scaling[adapter]
        return result.to(previous_dtype)


class SimpleExpertBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, expert_num: int):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Linear(in_features, out_features, bias=False) for _ in range(expert_num)
        ])

    def forward(self, x: torch.Tensor):
        return [expert(x) for expert in self.experts]
