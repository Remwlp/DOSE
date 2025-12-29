#!/usr/bin/env python3
"""Unified evaluation script: supports all combinations of LLaVA/Qwen + LoRA/MoE-LoRA/CLMoE/DoSE"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor

from clmoe_peft.dose import (
    DEFAULT_TASK_FAMILIES,
    DoSETaskRouterWrapper,
    DoSEConfig,
    DoSEModel,
)
from clmoe_peft.clmoe import CLMoEMoELoraConfig, CLMoEMoELoraModel
from clmoe_peft.task_router import TaskRouterWrapper
from clmoe_peft.simple_moe_lora import SimpleMoELoraConfig, SimpleMoELoraModel
from peft import LoraConfig, get_peft_model
from data_utils import TaskVocabulary, build_prompt_and_answer, enumerate_mcq_variants

ANSWER_PATTERN = re.compile(r"^([A-E])", re.IGNORECASE | re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified evaluation script: supports multiple model and method combinations")
    parser.add_argument("--data-path", default="datasets/test.jsonl", help="Test data file")
    parser.add_argument("--model-path", required=True, help="Training output directory (contains checkpoint and metadata)")
    parser.add_argument("--base-model-path", default="", help="Base model path (overrides metadata settings)")
    parser.add_argument("--method", choices=["lora", "moe_lora", "clmoe", "dose"], required=True, help="Training method")
    parser.add_argument("--model-type", choices=["llava", "qwen"], required=True, help="Model type")
    parser.add_argument("--image-root", default="./data/img")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=[
            "is_sarcastic",
            "sarcasm_mechanism",
            "dominant_modality",
            "sarcastic_intent",
            "target_qa",
            "object_qa",
        ],
    )
    parser.add_argument("--output-dir", default="outputs/unified_eval")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit sample count for debugging")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation (default: 8)")
    parser.add_argument("--torch-dtype", default="bfloat16", help="Torch data type (bfloat16, float16, float32, auto)")
    parser.add_argument("--device", default="cuda:0", help="Inference device")
    parser.add_argument("--device-map", default="", help="Optional accelerate device_map")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for image loading")
    parser.add_argument("--resume", action="store_true", help="Resume evaluation from existing predictions.jsonl")
    return parser.parse_args()


class TaskMetrics:
    def __init__(self, name: str) -> None:
        self.name = name
        self.correct = 0
        self.total = 0
        self.unanswered = 0

    def update(self, gold: Optional[str], pred: Optional[str]) -> None:
        if gold is None:
            return
        self.total += 1
        if pred is None:
            self.unanswered += 1
            return
        if pred == gold:
            self.correct += 1

    def summary(self) -> Dict:
        accuracy = self.correct / self.total if self.total else 0.0
        return {
            "task": self.name,
            "total": self.total,
            "correct": self.correct,
            "accuracy": accuracy,
            "unanswered": self.unanswered,
        }


def extract_answer(response: str) -> Optional[str]:
    response = (response or "").strip()
    if not response:
        return None
    first = response[0].upper()
    if first in "ABCDE":
        return first
    match = ANSWER_PATTERN.search(response)
    if match:
        return match.group(1).upper()
    return None


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def resolve_torch_dtype(name: str):
    lowered = name.strip().lower()
    if lowered == "auto":
        return "auto"
    for candidate in {name, lowered}:
        if hasattr(torch, candidate):
            value = getattr(torch, candidate)
            if isinstance(value, torch.dtype):
                return value
    raise ValueError(f"Unsupported torch dtype: '{name}'")


def load_metadata(model_dir: Path, method: str) -> Dict:
    """Load corresponding metadata file based on method"""
    metadata_files = {
        "lora": "ablation_metadata.json",
        "moe_lora": "ablation_metadata.json",
        "clmoe": "clmoe_metadata.json",
        "DoSE": "DoSE_metadata.json",
    }
    metadata_path = model_dir / metadata_files[method]
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_checkpoint_file(model_dir: Path, metadata: Dict) -> Path:
    """Find adapter checkpoint file"""
    artifacts = metadata.get("artifacts", {})
    candidates = []
    
    adapter_name = artifacts.get("adapter_checkpoint")
    if adapter_name:
        candidates.append(adapter_name)
    
    candidates.extend(["adapter_model.safetensors", "model.safetensors"])
    
    for name in candidates:
        if not name:
            continue
        candidate_path = model_dir / name
        if candidate_path.exists():
            print(f"[Eval] Loading adapter weights: {candidate_path}")
            return candidate_path
    
    raise FileNotFoundError(f"Adapter checkpoint file not found, searched: {candidates}")


def load_processor(model_path: str, base_model_path: str):
    """Load processor"""
    try:
        return AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        print(f"[Eval] Failed to load processor from {model_path}, using {base_model_path}")
        return AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)


def instantiate_base_model(base_model_path: str, torch_dtype, device_map: Optional[str], model_type: str):
    """Instantiate base model"""
    config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    architecture = (config.architectures or [None])[0]
    if architecture is None:
        raise ValueError("Cannot determine model architecture from config")
    
    module = importlib.import_module(f"transformers.models.{config.model_type}.modeling_{config.model_type}")
    model_cls = getattr(module, architecture)
    
    kwargs = {"trust_remote_code": True, "config": config}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if device_map:
        kwargs["device_map"] = device_map
    
    base_model = model_cls.from_pretrained(base_model_path, **kwargs)
    base_model.config.use_cache = False
    return base_model, config


def load_lora_model(args: argparse.Namespace, metadata: Dict):
    """Load standard LoRA model"""
    lora_meta = metadata.get("lora", {})
    base_model_path = args.base_model_path or metadata.get("base_model")
    
    dtype_choice = resolve_torch_dtype(args.torch_dtype)
    torch_dtype = None if dtype_choice == "auto" else dtype_choice
    device_map = args.device_map or None
    
    base_model, _ = instantiate_base_model(base_model_path, torch_dtype, device_map, args.model_type)
    
    # Get target_modules, with fallback defaults
    target_modules = metadata.get("target_modules")
    if not target_modules:
        # Default target modules for different model types
        if args.model_type == "llava":
            target_modules = ["up_proj", "down_proj", "gate_proj"]
        else:  # qwen
            target_modules = ["up_proj", "down_proj", "gate_proj"]
    
    lora_config = LoraConfig(
        r=lora_meta.get("r", 16),
        lora_alpha=lora_meta.get("lora_alpha", 32),
        lora_dropout=lora_meta.get("lora_dropout", 0.05),
        target_modules=target_modules,
        inference_mode=True,
    )
    
    model = get_peft_model(base_model, lora_config)
    
    # Load weights
    state_path = resolve_checkpoint_file(Path(args.model_path), metadata)
    state_dict = load_file(str(state_path), device="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    if missing:
        print(f"[Eval] Warning: missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[Eval] Warning: unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    
    # Move to device
    move_kwargs: Dict = {}
    if torch_dtype is not None:
        move_kwargs["dtype"] = torch_dtype
    if device_map is None and args.device and args.device.lower() != "auto":
        move_kwargs["device"] = torch.device(args.device)
    if move_kwargs:
        model.to(**move_kwargs)
    
    model.eval()
    return model, None


def load_moe_lora_model(args: argparse.Namespace, metadata: Dict):
    """Load Simple MoE LoRA model"""
    lora_meta = metadata.get("lora", {})
    base_model_path = args.base_model_path or metadata.get("base_model")
    
    dtype_choice = resolve_torch_dtype(args.torch_dtype)
    torch_dtype = None if dtype_choice == "auto" else dtype_choice
    device_map = args.device_map or None
    
    base_model, _ = instantiate_base_model(base_model_path, torch_dtype, device_map, args.model_type)
    
    # Get target_modules, with fallback defaults
    target_modules = metadata.get("target_modules")
    if not target_modules:
        if args.model_type == "llava":
            target_modules = ["q_proj", "v_proj"]
        else:  # qwen
            target_modules = ["q_proj", "v_proj"]
    
    adapter_type = metadata.get("adapter_type", "moe_lora")
    lora_config = SimpleMoELoraConfig(
        r=lora_meta.get("r", 16),
        lora_alpha=lora_meta.get("lora_alpha", 32),
        lora_dropout=lora_meta.get("lora_dropout", 0.05),
        target_modules=target_modules,
        inference_mode=True,
        expert_num=lora_meta.get("expert_num", 4),
        router_dropout=lora_meta.get("router_dropout", 0.0),
    )
    
    adapters = {adapter_type: lora_config}
    model = SimpleMoELoraModel(base_model, adapters, adapter_type)
    
    # Load weights
    state_path = resolve_checkpoint_file(Path(args.model_path), metadata)
    state_dict = load_file(str(state_path), device="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    if missing:
        print(f"[Eval] Warning: missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[Eval] Warning: unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    
    # Move to device
    move_kwargs: Dict = {}
    if torch_dtype is not None:
        move_kwargs["dtype"] = torch_dtype
    if device_map is None and args.device and args.device.lower() != "auto":
        move_kwargs["device"] = torch.device(args.device)
    if move_kwargs:
        model.to(**move_kwargs)
    
    model.eval()
    return model, None


def load_clmoe_model(args: argparse.Namespace, metadata: Dict):
    """Load CLMoE model"""
    lora_meta = metadata.get("lora", {})
    task_vocab = TaskVocabulary.from_dict(metadata.get("task_vocab", {}))
    base_model_path = args.base_model_path or metadata.get("base_model")
    
    dtype_choice = resolve_torch_dtype(args.torch_dtype)
    torch_dtype = None if dtype_choice == "auto" else dtype_choice
    device_map = args.device_map or None
    
    base_model, _ = instantiate_base_model(base_model_path, torch_dtype, device_map, args.model_type)
    
    # Get target_modules, with fallback defaults
    target_modules = metadata.get("target_modules")
    if not target_modules:
        if args.model_type == "llava":
            target_modules = ["q_proj", "v_proj"]
        else:  # qwen
            target_modules = ["q_proj", "v_proj"]
    
    lora_config = CLMoEMoELoraConfig(
        r=lora_meta.get("r", 16),
        lora_alpha=lora_meta.get("lora_alpha", 32),
        lora_dropout=lora_meta.get("lora_dropout", 0.05),
        target_modules=target_modules,
        inference_mode=True,
        expert_num=lora_meta.get("expert_num", 4),
        router_dropout=lora_meta.get("router_dropout", 0.0),
        global_router_weight=lora_meta.get("global_router_weight", 0.5),
        task_embedding_dim=lora_meta.get("task_embedding_dim", 32),
    )
    
    adapter_name = metadata.get("adapter_name", "clmoe")
    adapters = {adapter_name: lora_config}
    lora_model = CLMoEMoELoraModel(base_model, adapters, adapter_name)
    
    wrapper = TaskRouterWrapper(
        lora_model,
        num_tasks=max(task_vocab.size, 1),
        expert_num=lora_config.expert_num,
    )
    
    # Load weights
    state_path = resolve_checkpoint_file(Path(args.model_path), metadata)
    state_dict = load_file(str(state_path), device="cpu")
    missing, unexpected = wrapper.load_state_dict(state_dict, strict=False)
    
    if missing:
        print(f"[Eval] Warning: missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[Eval] Warning: unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    
    # Move to device
    move_kwargs: Dict = {}
    if torch_dtype is not None:
        move_kwargs["dtype"] = torch_dtype
    if device_map is None and args.device and args.device.lower() != "auto":
        move_kwargs["device"] = torch.device(args.device)
    if move_kwargs:
        wrapper.to(**move_kwargs)
    
    wrapper.eval()
    return wrapper, task_vocab


def load_DoSE_model(args: argparse.Namespace, metadata: Dict):
    """Load DoSE model"""
    lora_meta = metadata.get("lora", {})
    task_vocab = TaskVocabulary.from_dict(metadata.get("task_vocab", {}))
    base_model_path = args.base_model_path or metadata.get("base_model")
    
    dtype_choice = resolve_torch_dtype(args.torch_dtype)
    torch_dtype = None if dtype_choice == "auto" else dtype_choice
    device_map = args.device_map or None
    
    base_model, _ = instantiate_base_model(base_model_path, torch_dtype, device_map, args.model_type)
    
    # Get target_modules, with fallback defaults
    target_modules = metadata.get("target_modules")
    if not target_modules:
        if args.model_type == "llava":
            target_modules = ["q_proj", "v_proj"]
        else:  # qwen
            target_modules = ["q_proj", "v_proj"]
    
    task_families = tuple(metadata.get("task_families", DEFAULT_TASK_FAMILIES))
    layer_indices = lora_meta.get("layer_indices")
    if layer_indices is not None:
        layer_indices = tuple(layer_indices)
    
    lora_config = DoSEConfig(
        r=lora_meta.get("r", 16),
        lora_alpha=lora_meta.get("lora_alpha", 32),
        lora_dropout=lora_meta.get("lora_dropout", 0.05),
        target_modules=target_modules,
        inference_mode=True,
        expert_num=lora_meta.get("expert_num", 4),
        router_dropout=lora_meta.get("router_dropout", 0.0),
        global_router_weight=lora_meta.get("global_router_weight", 0.5),
        shared_rank=lora_meta.get("shared_rank", 8),
        private_rank=lora_meta.get("private_rank", 8),
        orthogonal_reg_weight=lora_meta.get("orthogonal_reg_weight", 0.0),
        task_families=task_families if task_families else DEFAULT_TASK_FAMILIES,
        layer_indices=layer_indices,
    )
    
    adapter_name = metadata.get("adapter_name", "DoSE_clmoe")
    adapters = {adapter_name: lora_config}
    lora_model = DoSEModel(base_model, adapters, adapter_name)
    
    wrapper = DoSETaskRouterWrapper(
        lora_model,
        num_tasks=max(task_vocab.size, 1),
        expert_num=lora_config.expert_num,
        task_family_map=task_vocab.family_map,
        task_families=lora_config.task_families,
    )
    
    # Load weights
    state_path = resolve_checkpoint_file(Path(args.model_path), metadata)
    state_dict = load_file(str(state_path), device="cpu")
    missing, unexpected = wrapper.load_state_dict(state_dict, strict=False)
    
    if missing:
        print(f"[Eval] Warning: missing keys: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[Eval] Warning: unexpected keys: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    
    # Move to device
    move_kwargs: Dict = {}
    if torch_dtype is not None:
        move_kwargs["dtype"] = torch_dtype
    if device_map is None and args.device and args.device.lower() != "auto":
        move_kwargs["device"] = torch.device(args.device)
    if move_kwargs:
        wrapper.to(**move_kwargs)
    
    wrapper.eval()
    return wrapper, task_vocab


def load_model(args: argparse.Namespace):
    """Load corresponding model based on method"""
    model_dir = Path(args.model_path)
    metadata = load_metadata(model_dir, args.method)
    
    loaders = {
        "lora": load_lora_model,
        "moe_lora": load_moe_lora_model,
        "clmoe": load_clmoe_model,
        "DoSE": load_DoSE_model,
    }
    
    return loaders[args.method](args, metadata)


def prepare_batch_inputs(batch_data: List[Dict], processor, model_device, args, task_vocab=None):
    """
    Prepare batch inputs, align input sequence lengths
    Returns: (inputs_dict, valid_indices, metadata_list)
    
    Note: LLaVA model does not support batch processing due to dynamic resolution design, 
    will fallback to processing one by one
    """
    valid_inputs = []
    valid_metadata = []
    valid_indices = []
    
    for idx, item in enumerate(batch_data):
        image = item["image"]
        prompt = item["prompt"]
        task_name = item["task_name"]
        
        # For clmoe/DoSE methods, check if task is valid
        if args.method in ["clmoe", "DoSE"]:
            if not (task_vocab and task_name in task_vocab.mapping):
                continue
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        try:
            inputs = processor.apply_chat_template(
                messages, 
                add_generation_prompt=True, 
                tokenize=True, 
                return_dict=True, 
                return_tensors="pt"
            )
            valid_inputs.append(inputs)
            valid_metadata.append(item)
            valid_indices.append(idx)
        except Exception as e:
            print(f"[Eval] Skip sample processing error: {e}")
            continue
    
    if not valid_inputs:
        return None, [], []
    
    # LLaVA model does not support batch processing (dynamic resolution), return single sample list for caller to process one by one
    if args.model_type == "llava":
        return valid_inputs, valid_indices, valid_metadata
    
    # Qwen model supports batch processing
    # Batch padding - align all inputs to same length
    max_len = max(inp["input_ids"].shape[-1] for inp in valid_inputs)
    
    padded_input_ids = []
    padded_attention_mask = []
    pixel_values_list = []
    image_grid_thw_list = []
    input_lengths = []
    
    # Get pad_token_id
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    
    for inputs in valid_inputs:
        seq_len = inputs["input_ids"].shape[-1]
        input_lengths.append(seq_len)
        pad_len = max_len - seq_len
        
        # Left padding (suitable for generation tasks)
        if pad_len > 0:
            padded_ids = torch.cat([
                torch.full((1, pad_len), pad_token_id, dtype=inputs["input_ids"].dtype),
                inputs["input_ids"]
            ], dim=-1)
            padded_mask = torch.cat([
                torch.zeros((1, pad_len), dtype=inputs["attention_mask"].dtype),
                inputs["attention_mask"]
            ], dim=-1)
        else:
            padded_ids = inputs["input_ids"]
            padded_mask = inputs["attention_mask"]
        
        padded_input_ids.append(padded_ids)
        padded_attention_mask.append(padded_mask)
        
        if "pixel_values" in inputs:
            pixel_values_list.append(inputs["pixel_values"])
        if "image_grid_thw" in inputs:
            image_grid_thw_list.append(inputs["image_grid_thw"])
    
    # Merge into batch
    batch_inputs = {
        "input_ids": torch.cat(padded_input_ids, dim=0).to(model_device),
        "attention_mask": torch.cat(padded_attention_mask, dim=0).to(model_device),
    }
    
    if pixel_values_list:
        batch_inputs["pixel_values"] = torch.cat(pixel_values_list, dim=0).to(model_device)
    if image_grid_thw_list:
        batch_inputs["image_grid_thw"] = torch.cat(image_grid_thw_list, dim=0).to(model_device)
    
    # Save original input length for later truncating generation part
    for i, meta in enumerate(valid_metadata):
        meta["_input_len"] = max_len  # Use unified padded length
        meta["_original_len"] = input_lengths[i]
    
    return batch_inputs, valid_indices, valid_metadata


def process_single_sample(model, inputs, meta, processor, args, task_vocab, metrics, outf):
    """Process inference for a single sample (used for LLaVA)"""
    model_device = next(model.parameters()).device
    
    # Move inputs to device
    inputs = {k: v.to(model_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    
    task_name = meta["task_name"]
    
    with torch.no_grad():
        if args.method in ["clmoe", "DoSE"]:
            task_id = task_vocab.encode(task_name)
            task_tensor = torch.tensor([task_id], device=model_device, dtype=torch.long)
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                task_ids=task_tensor,
            )
        else:
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
    
    output_ids = generated[:, input_len:]
    text = processor.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    
    pred_letter = extract_answer(text)
    gold_letter = meta["gold"]
    
    metrics[task_name].update(gold_letter, pred_letter)
    
    outf.write(
        json.dumps(
            {
                "id": meta.get("sample_id"),
                "task": task_name,
                "prompt": meta["prompt"],
                "gold": gold_letter,
                "prediction": pred_letter,
                "raw_output": text,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def process_batch(model, batch_inputs, batch_metadata, processor, args, task_vocab, metrics, outf):
    """Process inference for a batch and update metrics
    
    For LLaVA model, batch_inputs is a list of individual inputs, need to process one by one
    For Qwen model, batch_inputs is a merged dictionary, can process in batch
    """
    if batch_inputs is None or not batch_metadata:
        return
    
    model_device = next(model.parameters()).device
    
    # LLaVA model: batch_inputs is a list, process one by one
    if isinstance(batch_inputs, list):
        for inputs, meta in zip(batch_inputs, batch_metadata):
            process_single_sample(model, inputs, meta, processor, args, task_vocab, metrics, outf)
        return
    
    # Qwen model: batch_inputs is a dictionary, process in batch
    batch_size = batch_inputs["input_ids"].shape[0]
    input_len = batch_inputs["input_ids"].shape[-1]
    
    with torch.no_grad():
        if args.method in ["clmoe", "DoSE"]:
            # Need task_ids - set for each sample in batch
            task_ids = []
            for meta in batch_metadata:
                task_name = meta["task_name"]
                task_id = task_vocab.encode(task_name)
                task_ids.append(task_id)
            
            task_tensor = torch.tensor(task_ids, device=model_device, dtype=torch.long)
            generated = model.generate(
                **batch_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                task_ids=task_tensor,
                pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            )
        else:
            # lora, moe_lora don't need task_ids
            generated = model.generate(
                **batch_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            )
    
    # Truncate generation part and decode
    output_ids = generated[:, input_len:]
    texts = processor.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    
    # Update metrics
    for i, (meta, text) in enumerate(zip(batch_metadata, texts)):
        pred_letter = extract_answer(text)
        gold_letter = meta["gold"]
        task_name = meta["task_name"]
        
        metrics[task_name].update(gold_letter, pred_letter)
        
        outf.write(
            json.dumps(
                {
                    "id": meta.get("sample_id"),
                    "task": task_name,
                    "prompt": meta["prompt"],
                    "gold": gold_letter,
                    "prediction": pred_letter,
                    "raw_output": text,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def load_existing_predictions(predictions_file: Path) -> Dict[str, Dict]:
    """
    Load existing prediction results
    Returns: {(sample_id, task_name): prediction_record}
    """
    existing = {}
    if predictions_file.exists():
        with predictions_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    key = (record.get("id"), record.get("task"))
                    existing[key] = record
                except json.JSONDecodeError:
                    continue
    return existing


def compute_metrics_from_predictions(predictions_file: Path, tasks: set) -> Dict:
    """
    Calculate metrics from complete predictions.jsonl
    Ensure using all prediction results, not just newly generated ones
    """
    metrics = {task: TaskMetrics(task) for task in tasks}
    
    if not predictions_file.exists():
        return metrics
    
    with predictions_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                task_name = record.get("task")
                if task_name not in tasks:
                    continue
                
                gold = record.get("gold")
                pred = record.get("prediction")
                metrics[task_name].update(gold, pred)
            except json.JSONDecodeError:
                continue
    
    return metrics


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_path)
    image_root = Path(args.image_root)
    batch_size = args.batch_size
    
    print(f"[Eval] Using batch_size={batch_size} for batch evaluation")
    
    # Prepare output directory
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_file = out_dir / "predictions.jsonl"
    
    # Check if resumption is needed
    existing_predictions = {}
    if args.resume and predictions_file.exists():
        existing_predictions = load_existing_predictions(predictions_file)
        print(f"[Eval] Resume mode: loaded {len(existing_predictions)} existing predictions")
    
    # Load model
    model, task_vocab = load_model(args)
    
    # Load processor
    base_model_path = args.base_model_path
    if not base_model_path:
        metadata = load_metadata(Path(args.model_path), args.method)
        base_model_path = metadata.get("base_model")
    
    processor = load_processor(args.base_model_path, base_model_path)
    model_device = next(model.parameters()).device
    
    # Prepare evaluation
    tasks = set(args.tasks)
    metrics = {task: TaskMetrics(task) for task in tasks}
    
    # First collect all variants to be evaluated
    all_eval_items = []
    print("[Eval] Preloading dataset...")
    
    with data_path.open("r", encoding="utf-8") as dataset:
        total = 0
        for line in dataset:
            if not line.strip():
                continue
            sample = json.loads(line)
            total += 1
            if args.max_samples and total > args.max_samples:
                break
            
            variants = [v for v in enumerate_mcq_variants(sample) if v["task_name"] in tasks]
            if not variants:
                continue
            
            image_path = Path(sample.get("image_url", ""))
            if not image_path.is_absolute():
                image_path = (image_root / image_path).resolve()
            
            for variant in variants:
                qa = build_prompt_and_answer(sample, variant)
                sample_id = sample.get("id")
                task_name = variant["task_name"]
                
                # Resumption: skip existing predictions
                if args.resume and (sample_id, task_name) in existing_predictions:
                    continue
                
                all_eval_items.append({
                    "sample_id": sample_id,
                    "image_path": str(image_path),
                    "prompt": qa["prompt"],
                    "gold": variant["answer"].upper(),
                    "task_name": task_name,
                })
    
    print(f"[Eval] Total {len(all_eval_items)} samples to evaluate" + 
          (f" (skipped {len(existing_predictions)} existing predictions)" if existing_predictions else ""))
    
    # Batch processing - use append mode (resumption) or write mode (fresh start)
    file_mode = "a" if args.resume and existing_predictions else "w"
    
    if all_eval_items:  # Only process if there are new samples to evaluate
        with predictions_file.open(file_mode, encoding="utf-8") as outf:
            batch_data = []
            
            for item in tqdm(all_eval_items, desc="Evaluating", unit="sample"):
                # Lazy load images
                try:
                    image = load_image(item["image_path"])
                except FileNotFoundError:
                    continue
                
                item["image"] = image
                batch_data.append(item)
                
                # Process when accumulated a full batch
                if len(batch_data) >= batch_size:
                    batch_inputs, valid_indices, batch_metadata = prepare_batch_inputs(
                        batch_data, processor, model_device, args, task_vocab
                    )
                    process_batch(model, batch_inputs, batch_metadata, processor, args, task_vocab, metrics, outf)
                    batch_data = []
                    
                    # Clear GPU memory
                    if batch_inputs is not None:
                        del batch_inputs
                    torch.cuda.empty_cache()
            
            # Process remaining samples
            if batch_data:
                batch_inputs, valid_indices, batch_metadata = prepare_batch_inputs(
                    batch_data, processor, model_device, args, task_vocab
                )
                process_batch(model, batch_inputs, batch_metadata, processor, args, task_vocab, metrics, outf)
    else:
        print("[Eval] All samples evaluated, no re-inference needed")
    
    # Important: Calculate final metrics from complete predictions.jsonl
    # This ensures using all prediction results, including previously saved from resumption and newly generated
    print("[Eval] Computing final metrics from complete predictions.jsonl...")
    final_metrics = compute_metrics_from_predictions(predictions_file, tasks)
    
    # Save results
    summary_path = out_dir / "metrics.json"
    summaries = {task: metric.summary() for task, metric in final_metrics.items()}
    
    # Calculate overall accuracy
    total_correct = sum(m.correct for m in final_metrics.values())
    total_samples = sum(m.total for m in final_metrics.values())
    overall_accuracy = total_correct / total_samples if total_samples else 0.0
    
    summaries["overall_accuracy"] = overall_accuracy
    summaries["total_correct"] = total_correct
    summaries["total_samples"] = total_samples
    
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    
    print(f"\nEvaluation completed!")
    print(f"Overall accuracy: {overall_accuracy:.4f} ({total_correct}/{total_samples})")
    print(f"Detailed metrics saved to: {summary_path}")


if __name__ == "__main__":
    main()
