#!/usr/bin/env python3
"""Train Qwen3-VL with DOSE (dual projection) MoE LoRA adapters on MCQ sarcasm tasks."""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from safetensors.torch import save_file

from transformers import (  # noqa: E402
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from dose.dose import (  # noqa: E402
    DEFAULT_TASK_FAMILIES,
    DOSETaskRouterWrapper,
    OSMoELoraConfig,
    OSMoELoraModel,
)
from dose.data_utils import (  # noqa: E402
    DocMSUPlusPlusDataset,
    Qwen3VLDOSEDataCollator,
    TaskVocabulary,
)

_RESERVED_TENSOR: Optional[torch.Tensor] = None
ADAPTER_STATE_FILENAME = "adapter_model.safetensors"
ADAPTER_KEYWORDS: Tuple[str, ...] = ("lora_", "dual_blocks", "task_embedding", "family_policy_table")
OPTIONAL_CONFIG_FILES: Tuple[str, ...] = (
    "generation_config.json",
    "preprocessor_config.json",
)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "module"):
        model = model.module  # type: ignore[assignment]
    return model


def is_adapter_key(name: str) -> bool:
    return any(keyword in name for keyword in ADAPTER_KEYWORDS)


def collect_adapter_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    actual = unwrap_model(model)
    adapter_state: Dict[str, torch.Tensor] = {}
    for name, tensor in actual.state_dict().items():
        if is_adapter_key(name):
            adapter_state[name] = tensor.detach().to("cpu")
    if not adapter_state:
        raise RuntimeError("No adapter parameters were found when exporting the DOSE LoRA checkpoint.")
    return adapter_state


def save_adapter_checkpoint(model: torch.nn.Module, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = collect_adapter_state_dict(model)
    adapter_path = output_dir / ADAPTER_STATE_FILENAME
    save_file(state_dict, str(adapter_path))
    print(f"[DOSE] Saved adapter-only checkpoint with {len(state_dict)} tensors to {adapter_path}.")
    return adapter_path


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def parse_layer_indices(text: str | None) -> Optional[Tuple[int, ...]]:
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    indices: set[int] = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_str, end_str = chunk.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                start, end = end, start
            indices.update(range(start, end + 1))
        else:
            indices.add(int(chunk))
    return tuple(sorted(indices)) if indices else None


def reserve_gpu_memory(megabytes: int, device_index: int) -> None:
    global _RESERVED_TENSOR
    if megabytes <= 0:
        return
    if not torch.cuda.is_available():
        print("[DOSE] --reserve-gpu-mem-mb ignored: CUDA is not available.")
        return
    bytes_to_reserve = int(megabytes) * 1024 * 1024
    if bytes_to_reserve <= 0:
        return
    device = torch.device(f"cuda:{device_index}")
    element_count = max(bytes_to_reserve, 1)
    try:
        with torch.cuda.device(device):
            _RESERVED_TENSOR = torch.empty(element_count, dtype=torch.uint8, device=device)
            torch.cuda.synchronize(device)
        print(f"[DOSE] Reserved approximately {megabytes} MB on {device} to stabilize VRAM usage.")
    except RuntimeError as exc:
        _RESERVED_TENSOR = None
        print(f"[DOSE] Failed to reserve GPU memory: {exc}")


def release_reserved_memory() -> None:
    global _RESERVED_TENSOR
    if _RESERVED_TENSOR is not None:
        device = _RESERVED_TENSOR.device
        del _RESERVED_TENSOR
        _RESERVED_TENSOR = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[DOSE] Released reserved GPU memory on {device}.")


def log_dataset_stats(name: str, dataset: DocMSUPlusPlusDataset | None, task_vocab: TaskVocabulary | None) -> None:
    if dataset is None or task_vocab is None:
        print(f"[DOSE] {name} split: empty")
        return
    doc_count = len(dataset.samples)
    instance_count = len(dataset)
    counts = Counter(variant["task_name"] for _, variant in dataset.instances)
    ordered = []
    for task_name, idx in task_vocab.mapping.items():
        if task_name in counts:
            ordered.append((task_name, counts[task_name], idx))
    missing = [(task, count, -1) for task, count in counts.items() if task not in task_vocab.mapping]
    ordered.extend(missing)
    ordered.sort(key=lambda item: item[2])
    print(f"[DOSE] {name} split => documents: {doc_count}, mcq instances: {instance_count}, tasks observed: {len(counts)}")
    for task_name, count, _ in ordered:
        print(f"    - {task_name}: {count}")


def load_samples(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_repo_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune Qwen3-VL with DOSE MoE LoRA adapters")
    parser.add_argument("--model-name", default="Qwen/Qwen3-VL-8B")
    parser.add_argument("--train-file", default="data/splits/train.jsonl")
    parser.add_argument("--eval-file", default="data/splits/val.jsonl")
    parser.add_argument("--output-dir", default="outputs/qwen_dose")
    parser.add_argument("--image-root", default="data/images")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--num-train-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--evaluation-steps", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=960)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--tf32", action="store_true", default=False)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--deepspeed",
        type=str,
        default="",
        help="Path to DeepSpeed config JSON. Leave empty to disable DeepSpeed integration.",
    )
    parser.add_argument(
        "--use-flash-attn",
        action="store_true",
        help="Enable FlashAttention/SDP fused kernels if available.",
    )
    parser.add_argument("--adapter-name", default="dose")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        nargs="*",
        default=[
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
    )
    parser.add_argument(
        "--lora-layer-indices",
        type=str,
        default="",
        help="Comma/range list of transformer layer indices to apply LoRA (e.g. '0-7,20,21'). Empty means all layers.",
    )
    parser.add_argument("--expert-num", type=int, default=4)
    parser.add_argument("--shared-rank", type=int, default=8)
    parser.add_argument("--private-rank", type=int, default=8)
    parser.add_argument("--orthogonal-weight", type=float, default=1e-3)
    parser.add_argument("--task-families", nargs="*", default=list(DEFAULT_TASK_FAMILIES))
    parser.add_argument("--router-dropout", type=float, default=0)
    parser.add_argument("--global-router-weight", type=float, default=0.5)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--reserve-gpu-mem-mb", type=int, default=0, help="Pre-reserve VRAM in MB to reduce fragmentation.")
    parser.add_argument("--reserve-gpu-device", type=int, default=0, help="CUDA device index for memory reservation.")
    return parser.parse_args()


def build_datasets(args: argparse.Namespace) -> Tuple[DocMSUPlusPlusDataset, DocMSUPlusPlusDataset | None, TaskVocabulary]:
    train_path = resolve_repo_path(args.train_file)
    image_root = resolve_repo_path(args.image_root)

    def _inject_image(sample: Dict) -> Dict:
        sample = dict(sample)
        image_ref = sample.get("image_url") or sample.get("image_id") or sample.get("id") or ""
        image_name = Path(str(image_ref)).name
        if image_name and "." not in image_name:
            image_name = f"{image_name}.jpg"
        image_path = Path(str(image_ref))
        if not image_path.is_absolute():
            image_path = image_root / image_name
        sample["image_id"] = image_name
        sample["image_url"] = str(image_path)
        return sample

    train_samples = [_inject_image(sample) for sample in load_samples(train_path)]
    
    # 支持不使用验证集的情况
    eval_samples = []
    if args.eval_file and args.eval_file.strip():
        eval_path = resolve_repo_path(args.eval_file)
        if eval_path.exists() and eval_path.is_file():
            eval_samples = [_inject_image(sample) for sample in load_samples(eval_path)]
    
    task_vocab = TaskVocabulary.build(train_samples + eval_samples)

    tmp_train_path = train_path
    tmp_eval_path = None
    if image_root != Path("."):
        tmp_dir = Path(args.output_dir) / "tmp_dose"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_train_path = tmp_dir / "train.jsonl"
        with tmp_train_path.open("w", encoding="utf-8") as f:
            for sample in train_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        if eval_samples:
            tmp_eval_path = tmp_dir / "val.jsonl"
            with tmp_eval_path.open("w", encoding="utf-8") as f:
                for sample in eval_samples:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    train_dataset = DocMSUPlusPlusDataset(tmp_train_path, task_vocab)
    eval_dataset = DocMSUPlusPlusDataset(tmp_eval_path, task_vocab) if eval_samples and tmp_eval_path else None
    return train_dataset, eval_dataset, task_vocab


def save_inference_artifacts(
    args: argparse.Namespace,
    task_vocab: TaskVocabulary,
    layer_indices: Optional[Tuple[int, ...]],
) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_configs: List[str] = []
    metadata = {
        "base_model": str(args.model_name),
        "adapter_name": args.adapter_name,
        "target_modules": args.target_modules,
        "task_families": list(args.task_families) if args.task_families else list(DEFAULT_TASK_FAMILIES),
        "task_vocab": task_vocab.to_dict(),
        "lora": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "expert_num": args.expert_num,
            "router_dropout": args.router_dropout,
            "global_router_weight": args.global_router_weight,
            "shared_rank": args.shared_rank,
            "private_rank": args.private_rank,
            "orthogonal_reg_weight": args.orthogonal_weight,
            "layer_indices": list(layer_indices) if layer_indices else None,
        },
        "artifacts": {
            "adapter_checkpoint": ADAPTER_STATE_FILENAME,
            "base_config": "config.json",
        },
    }
    meta_path = output_dir / "dose_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    base_config = Path(args.model_name) / "config.json"
    if base_config.exists():
        shutil.copy2(base_config, output_dir / "config.json")
    for cfg_name in OPTIONAL_CONFIG_FILES:
        src = Path(args.model_name) / cfg_name
        if src.exists():
            shutil.copy2(src, output_dir / cfg_name)
            extra_configs.append(cfg_name)
    if extra_configs:
        metadata["artifacts"]["extra_configs"] = extra_configs
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    layer_indices = parse_layer_indices(args.lora_layer_indices)
    reserve_gpu_memory(args.reserve_gpu_mem_mb, args.reserve_gpu_device)

    deepspeed_config: Optional[str] = None
    if args.deepspeed:
        ds_path = Path(args.deepspeed)
        if not ds_path.is_absolute():
            ds_path = (REPO_ROOT / ds_path).resolve()
        if not ds_path.exists():
            raise FileNotFoundError(f"DeepSpeed config not found at {ds_path}")
        deepspeed_config = str(ds_path)

    if args.use_flash_attn:
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
            print("[DOSE] FlashAttention/SDP kernels enabled.")
        except AttributeError:
            print("[DOSE] FlashAttention kernels not available in this PyTorch build.")

    train_dataset, eval_dataset, task_vocab = build_datasets(args)
    if len(train_dataset) == 0:
        raise ValueError("Training split is empty. Please check --train-file.")
    if eval_dataset is not None and len(eval_dataset) == 0:
        eval_dataset = None

    log_dataset_stats("train", train_dataset, task_vocab)
    if eval_dataset is not None:
        log_dataset_stats("eval", eval_dataset, task_vocab)
    else:
        print("[DOSE] eval split: skipped (empty or not provided)")

    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    config = AutoConfig.from_pretrained(args.model_name, trust_remote_code=True)
    architecture = (config.architectures or [None])[0]
    if architecture is None:
        raise ValueError("Unable to determine architecture from config; please set config.architectures.")
    module = importlib.import_module(f"transformers.models.{config.model_type}.modeling_{config.model_type}")
    model_cls = getattr(module, architecture)
    base_model = model_cls.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    collator = Qwen3VLDOSEDataCollator(processor, tokenizer, max_length=args.max_length)

    peft_config = OSMoELoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        inference_mode=False,
        expert_num=args.expert_num,
        router_dropout=args.router_dropout,
        global_router_weight=args.global_router_weight,
        shared_rank=args.shared_rank,
        private_rank=args.private_rank,
        orthogonal_reg_weight=args.orthogonal_weight,
        task_families=tuple(args.task_families) if args.task_families else DEFAULT_TASK_FAMILIES,
        layer_indices=layer_indices,
    )

    adapters = {args.adapter_name: peft_config}
    model = OSMoELoraModel(base_model, adapters, args.adapter_name)
    model.enable_input_require_grads()

    wrapped_model = DOSETaskRouterWrapper(
        model,
        num_tasks=max(task_vocab.size, 1),
        expert_num=args.expert_num,
        task_family_map=task_vocab.family_map,
    )

    gradient_kwargs = {}
    if args.gradient_checkpointing:
        gradient_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
    save_steps=args.save_steps,
    eval_steps=args.evaluation_steps,
    eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        report_to=["none"],
        remove_unused_columns=False,
        bf16=bool(args.bf16),
        gradient_checkpointing=args.gradient_checkpointing,
        deepspeed=deepspeed_config,
        **gradient_kwargs,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    trainer = Trainer(
        model=wrapped_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    try:
        trainer.train()
        trainer.save_state()
        trainer.save_model()
        if trainer.is_world_process_zero():
            save_adapter_checkpoint(trainer.model, Path(args.output_dir))
            save_inference_artifacts(args, task_vocab, layer_indices)

        if args.push_to_hub:
            trainer.push_to_hub()
    finally:
        release_reserved_memory()


if __name__ == "__main__":
    main()
