#!/usr/bin/env python3
"""Evaluate Qwen3-VL (base or DOSE fine-tuned) on MCQ sarcasm subtasks."""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from PIL import Image
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor

from dose.dose import (
    DEFAULT_TASK_FAMILIES,
    DOSETaskRouterWrapper,
    OSMoELoraConfig,
    OSMoELoraModel,
)
from dose.data_utils import TaskVocabulary, build_prompt_and_answer, enumerate_mcq_variants

ANSWER_PATTERN = re.compile(r"^([A-E])", re.IGNORECASE | re.MULTILINE)
DEFAULT_ADAPTER_FILENAME = "adapter_model.safetensors"
LEGACY_MODEL_FILENAME = "model.safetensors"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MCQ sarcasm tasks with Qwen3-VL")
    parser.add_argument("--data-path", default="data/splits/test.jsonl")
    parser.add_argument("--model-path", default="outputs/qwen_dose")
    parser.add_argument(
        "--base-model-path",
        default="Qwen/Qwen3-VL-8B",
        help="Path to the original base model weights/config (overrides metadata).",
    )
    parser.add_argument(
        "--metadata-path",
        default="",
        help="Optional explicit path to dose_metadata.json (defaults to <model_path>/dose_metadata.json).",
    )
    parser.add_argument("--image-root", default="data/images")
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
    parser.add_argument("--output-dir", default="outputs/dose_eval")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for debugging")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--torch-dtype", default="bfloat16", help="Torch dtype for loading the base model (e.g., bfloat16, float16, float32, auto)")
    parser.add_argument("--device", default="cuda:0", help="Device for inference (set to 'cpu' to stay on CPU).")
    parser.add_argument("--device-map", default="", help="Optional accelerate device_map passed to from_pretrained.")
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


def resolve_image_path(sample: Dict, image_root: Path) -> Path:
    image_ref = sample.get("image_url") or sample.get("image_id") or sample.get("id") or ""
    image_path = Path(str(image_ref))
    if not image_path.name and sample.get("id"):
        image_path = Path(f"{sample['id']}.jpg")
    if image_path.name and not image_path.suffix:
        image_path = image_path.with_suffix(".jpg")
    if not image_path.is_absolute():
        image_path = image_root / image_path.name
    return image_path.resolve()


def load_processor(model_path: str, base_model_path: str):
    try:
        return AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except Exception as exc:
        print(f"[DOSE-Eval] Failed to load processor from {model_path}: {exc}\n"
              f"[DOSE-Eval] Falling back to {base_model_path}.")
        return AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)


def resolve_torch_dtype(name: str):
    lowered = name.strip().lower()
    if lowered == "auto":
        return "auto"
    for candidate in {name, lowered}:
        if hasattr(torch, candidate):
            value = getattr(torch, candidate)
            if isinstance(value, torch.dtype):
                return value
    raise ValueError(f"Unsupported torch dtype '{name}'.")


def resolve_repo_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else REPO_ROOT / path


def load_metadata(model_dir: Path, override: str) -> Dict:
    metadata_path = Path(override) if override else model_dir / "dose_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"DOSE metadata not found at {metadata_path}.")
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_checkpoint_file(model_dir: Path, metadata: Dict) -> Path:
    artifacts = metadata.get("artifacts", {}) if isinstance(metadata, dict) else {}
    candidates = []
    adapter_name = artifacts.get("adapter_checkpoint") if isinstance(artifacts, dict) else None
    if adapter_name:
        candidates.append(adapter_name)
    candidates.append(DEFAULT_ADAPTER_FILENAME)
    candidates.append(LEGACY_MODEL_FILENAME)
    seen = set()
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        candidate_path = model_dir / name
        if candidate_path.exists():
            print(f"[DOSE-Eval] Loading adapter weights from {candidate_path}.")
            return candidate_path
    raise FileNotFoundError(
        f"No adapter checkpoints found in {model_dir}. Looked for {candidates}."
    )


def build_lora_config(metadata: Dict) -> OSMoELoraConfig:
    lora_meta = metadata.get("lora", {})
    task_families = tuple(metadata.get("task_families", DEFAULT_TASK_FAMILIES))
    layer_indices = lora_meta.get("layer_indices")
    if layer_indices is not None:
        layer_indices = tuple(layer_indices)
    return OSMoELoraConfig(
        r=lora_meta.get("r", 16),
        lora_alpha=lora_meta.get("lora_alpha", 32),
        lora_dropout=lora_meta.get("lora_dropout", 0.05),
        target_modules=metadata.get("target_modules"),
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


def instantiate_base_model(base_model_path: str, torch_dtype, device_map: Optional[str]):
    config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    architecture = (config.architectures or [None])[0]
    if architecture is None:
        raise ValueError("Unable to determine architecture from base model config.")
    module = importlib.import_module(f"transformers.models.{config.model_type}.modeling_{config.model_type}")
    model_cls = getattr(module, architecture)
    kwargs = {
        "trust_remote_code": True,
        "config": config,
    }
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if device_map:
        kwargs["device_map"] = device_map
    base_model = model_cls.from_pretrained(base_model_path, **kwargs)
    base_model.config.use_cache = False
    return base_model, config


def load_dose_model(args: argparse.Namespace) -> tuple[DOSETaskRouterWrapper, TaskVocabulary]:
    model_dir = Path(args.model_path)
    metadata = load_metadata(model_dir, args.metadata_path)
    task_vocab = TaskVocabulary.from_dict(metadata.get("task_vocab", {}))
    lora_config = build_lora_config(metadata)
    base_model_path = args.base_model_path or metadata.get("base_model", args.base_model_path)
    dtype_choice = resolve_torch_dtype(args.torch_dtype)
    torch_dtype = None if dtype_choice == "auto" else dtype_choice
    device_map = args.device_map or None
    base_model, _ = instantiate_base_model(base_model_path, torch_dtype, device_map)
    adapter_name = metadata.get("adapter_name", "dose")
    adapters = {adapter_name: lora_config}
    lora_model = OSMoELoraModel(base_model, adapters, adapter_name)
    wrapper = DOSETaskRouterWrapper(
        lora_model,
        num_tasks=max(task_vocab.size, 1),
        expert_num=lora_config.expert_num,
        task_family_map=task_vocab.family_map,
        task_families=lora_config.task_families,
    )
    state_path = resolve_checkpoint_file(model_dir, metadata)
    state_dict = load_file(str(state_path), device="cpu")
    missing, unexpected = wrapper.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[DOSE-Eval] WARNING: Missing keys when loading checkpoint: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[DOSE-Eval] WARNING: Unexpected keys when loading checkpoint: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    move_kwargs: Dict = {}
    if torch_dtype is not None:
        move_kwargs["dtype"] = torch_dtype
    if device_map is None and args.device and args.device.lower() != "auto":
        move_kwargs["device"] = torch.device(args.device)
    if move_kwargs:
        wrapper.to(**move_kwargs)
    wrapper.eval()
    return wrapper, task_vocab

def main() -> None:
    args = parse_args()
    data_path = resolve_repo_path(args.data_path)
    image_root = resolve_repo_path(args.image_root)
    model, task_vocab = load_dose_model(args)
    processor = load_processor(args.model_path, args.base_model_path)
    model_device = next(model.parameters()).device

    tasks = set(args.tasks)
    metrics = {task: TaskMetrics(task) for task in tasks}
    args.output_dir = str(Path(args.output_dir))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_file = out_dir / "predictions.jsonl"
    with data_path.open("r", encoding="utf-8") as dataset, predictions_file.open("w", encoding="utf-8") as outf:
        total = 0
        for line in tqdm(dataset, desc="Evaluating", unit="sample"):
            if not line.strip():
                continue
            sample = json.loads(line)
            total += 1
            if args.max_samples and total > args.max_samples:
                break

            variants = [v for v in enumerate_mcq_variants(sample) if v["task_name"] in tasks]
            if not variants:
                continue

            image_path = resolve_image_path(sample, image_root)
            try:
                image = load_image(image_path)
            except FileNotFoundError:
                continue

            for variant in variants:
                qa = build_prompt_and_answer(sample, variant)
                gold_letter = variant["answer"].upper()
                prompt = qa["prompt"]
                task_name = variant["task_name"]
                if task_name not in task_vocab.mapping:
                    print(f"[DOSE-Eval] Skipping unknown task '{task_name}'.")
                    continue
                task_id = task_vocab.encode(task_name)

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[chat], images=[image], return_tensors="pt")
                inputs = {k: v.to(model_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                task_tensor = torch.tensor([task_id], device=model_device, dtype=torch.long)
                with torch.no_grad():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        task_ids=task_tensor,
                    )
                output_ids = generated[:, inputs["input_ids"].shape[-1]:]
                text = processor.batch_decode(
                    output_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
                pred_letter = extract_answer(text)
                metrics[variant["task_name"]].update(gold_letter, pred_letter)
                outf.write(
                    json.dumps(
                        {
                            "id": sample.get("id"),
                            "task": variant["task_name"],
                            "prompt": prompt,
                            "gold": gold_letter,
                            "prediction": pred_letter,
                            "raw_output": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    summary_path = out_dir / "metrics.json"
    summaries = {task: metric.summary() for task, metric in metrics.items()}
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    print("Evaluation complete. Metrics saved to", summary_path)


if __name__ == "__main__":
    main()
