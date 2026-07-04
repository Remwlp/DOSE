from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from PIL import Image
from qwen_vl_utils import process_vision_info

if TYPE_CHECKING:
    import torch

SYSTEM_PROMPT = "You are a multimodal sarcasm analysis assistant. Reason over images and text carefully before answering."


MCQ_TASK_CONFIGS: Dict[str, Dict] = {
    "is_sarcastic": {
        "type": "scalar",
        "field": "is_sarcastic",
        "prompt": "Does the paired article (image + text) employ sarcasm? Respond with ONLY the option letter (A or B).",
        "options": [("A", "Yes"), ("B", "No")],
        "require_sarcastic": False,
        "family": "sarcasm_detection",
    },
    "sarcasm_mechanism": {
        "type": "scalar",
        "field": "sarcasm_mechanism",
        "prompt": "Which mechanism best captures how the sarcasm is conveyed? Respond with ONLY the letter (A-E).",
        "options": [
            ("A", "Direct Image-Text Contradiction"),
            ("B", "Text-led Contextualization"),
            ("C", "Image-led Punchline"),
            ("D", "Situational Mismatch"),
            ("E", "Single-modality Dominant"),
        ],
        "require_sarcastic": True,
        "family": "sarcasm_mechanism",
    },
    "dominant_modality": {
        "type": "scalar",
        "field": "dominant_modality",
        "prompt": "Which modality contributes most to the sarcasm? Respond with ONLY the letter (A-C).",
        "options": [
            ("A", "Text-dominant"),
            ("B", "Image-dominant"),
            ("C", "Equal contribution"),
        ],
        "require_sarcastic": True,
        "family": "sarcasm_dominant_modality",
    },
    "sarcastic_intent": {
        "type": "scalar",
        "field": "sarcastic_intent",
        "prompt": "What is the main intent of the sarcasm? Respond with ONLY the letter (A-E).",
        "options": [
            ("A", "To criticize/expose"),
            ("B", "To express discontent"),
            ("C", "To provoke thought"),
            ("D", "To entertain readers"),
            ("E", "To create absurdity"),
        ],
        "require_sarcastic": True,
        "family": "sarcasm_intent",
    },
    "target_qa": {
        "type": "qa",
        "qa_key": "target_qa",
        "require_sarcastic": True,
        "family": "sarcasm_explanation",
        "prompt": "Answer the following question about the sarcasm target. Respond with ONLY the letter (A-D).",
    },
    "object_qa": {
        "type": "qa",
        "qa_key": "object_qa",
        "require_sarcastic": True,
        "family": "sarcasm_object",
        "prompt": "Answer the following question about the sarcasm objects. Respond with ONLY the letter (A-E).",
    },
}


def _ensure_dict(node):
    return node if isinstance(node, dict) else {}


def _is_positive(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"yes", "y", "true", "1"}
    return bool(value)


def _normalize_label(value: str) -> str:
    return str(value).strip().lower()


INTENT_ALIASES = {
    "to expose": "to criticize/expose",
}


def _match_option(value: str, options: List[Tuple[str, str]]) -> str | None:
    if value is None:
        return None
    normalized = _normalize_label(value)
    normalized = INTENT_ALIASES.get(normalized, normalized)
    for letter, label in options:
        if normalized == _normalize_label(label):
            return letter
    return None


def enumerate_mcq_variants(sample: Dict, allowed_tasks: Optional[set] = None) -> List[Dict[str, str]]:
    """Enumerate all MCQ task variants for a sample.
    
    Args:
        sample: The data sample
        allowed_tasks: Optional set of task names to filter. If None, check sample's 
                      _active_tasks field, or use all tasks if that's also absent.
    
    Returns:
        List of task variant dictionaries
    """
    # Determine which tasks are allowed
    if allowed_tasks is None:
        # Check if sample has _active_tasks field (for task OOD splits)
        active_tasks = sample.get("_active_tasks")
        if active_tasks:
            allowed_tasks = set(active_tasks)
    
    question = _ensure_dict(sample.get("question"))
    variants: List[Dict[str, str]] = []
    is_sarcastic = _is_positive(question.get("is_sarcastic"))

    for task_name, cfg in MCQ_TASK_CONFIGS.items():
        # Skip task if not in allowed_tasks (when filtering is enabled)
        if allowed_tasks is not None and task_name not in allowed_tasks:
            continue
            
        require_sarcastic = cfg.get("require_sarcastic", False)
        family = cfg.get("family", "sarcasm_detection")
        if cfg.get("type") == "scalar":
            value = question.get(cfg.get("field"))
            if not value:
                continue
            if require_sarcastic and not is_sarcastic:
                continue
            answer_letter = _match_option(value, cfg["options"])
            if not answer_letter:
                continue
            variants.append(
                {
                    "task_name": task_name,
                    "question_text": cfg["prompt"],
                    "options": cfg["options"],
                    "answer": answer_letter,
                    "task_family": family,
                }
            )
        elif cfg.get("type") == "qa":
            qa_data = _ensure_dict(question.get(cfg.get("qa_key")))
            if not qa_data:
                continue
            if require_sarcastic and not is_sarcastic:
                continue
            answer = qa_data.get("answer")
            question_text = qa_data.get("question")
            if not answer or not question_text:
                continue
            variants.append(
                {
                    "task_name": task_name,
                    "question_text": question_text.strip(),
                    "options": [],
                    "answer": answer.strip().upper(),
                    "task_family": family,
                }
            )

    return variants


def build_prompt_and_answer(sample: Dict, variant: Dict[str, str]) -> Dict[str, str]:
    article_text = sample.get("text", "").strip()
    lines = [
        "You are evaluating a news-style meme for sarcasm.",
        "Consider both the image and the accompanying article text before answering.",
        "",
        f"Article text: {article_text}",
        "",
        f"Question: {variant['question_text']}",
    ]
    options: List[Tuple[str, str]] = variant.get("options", [])
    if options:
        lines.append("")
        lines.append("Options:")
        for letter, label in options:
            lines.append(f"{letter}. {label}")
    lines.append("")
    lines.append("Respond with ONLY the uppercase option letter (e.g., A).")
    prompt = "\n".join(lines)
    return {"prompt": prompt, "response": variant["answer"]}


@dataclass
class TaskVocabulary:
    mapping: Dict[str, int]
    family_map: Dict[int, str]

    @classmethod
    def build(cls, samples: List[Dict]) -> "TaskVocabulary":
        mapping: Dict[str, int] = {}
        family_map: Dict[int, str] = {}
        for sample in samples:
            for variant in enumerate_mcq_variants(sample):
                name = variant["task_name"]
                if name not in mapping:
                    idx = len(mapping)
                    mapping[name] = idx
                    family_map[idx] = variant.get("task_family", "sarcasm_detection")
        return cls(mapping=mapping, family_map=family_map)

    def encode(self, task_name: str) -> int:
        if task_name not in self.mapping:
            raise KeyError(f"Unknown task '{task_name}'. Rebuild vocabulary with all splits.")
        return self.mapping[task_name]

    @property
    def size(self) -> int:
        return len(self.mapping)

    def to_dict(self) -> Dict:
        return {
            "mapping": self.mapping,
            "family_map": {str(idx): family for idx, family in self.family_map.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "TaskVocabulary":
        mapping_raw = data.get("mapping", {})
        mapping = {str(name): int(idx) for name, idx in mapping_raw.items()}
        family_raw = data.get("family_map", {})
        family_map = {int(idx): str(family) for idx, family in family_raw.items()}
        return cls(mapping=mapping, family_map=family_map)


class DocMSUPlusPlusDataset:
    def __init__(self, path: Path, task_vocab: TaskVocabulary):
        with path.open("r", encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]
        self.task_vocab = task_vocab
        self.instances: List[tuple[int, Dict[str, str]]] = []
        for idx, sample in enumerate(self.samples):
            for variant in enumerate_mcq_variants(sample):
                self.instances.append((idx, variant))

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Dict:
        sample_idx, variant = self.instances[idx]
        sample = self.samples[sample_idx]
        qa = build_prompt_and_answer(sample, variant)
        image_ref = sample.get("image_url") or sample.get("image_id") or sample.get("id") or ""
        image_path = Path(str(image_ref)).expanduser()
        if image_path.name and not image_path.suffix:
            image_path = image_path.with_suffix(".jpg")
        return {
            "prompt_text": qa["prompt"],
            "response_text": qa["response"],
            "image_path": image_path,
            "task_id": self.task_vocab.encode(variant["task_name"]),
        }


class Qwen3VLDOSEDataCollator:
    def __init__(self, processor, tokenizer, max_length: int = 8192, return_task_ids: bool = True):
        self.processor = processor
        self.tokenizer = tokenizer
        pad_token = tokenizer.pad_token_id or tokenizer.eos_token_id
        if pad_token is None:
            raise ValueError("pad_token_id and eos_token_id are both None; cannot pad sequences.")
        self.pad_token_id = pad_token
        self.max_length = max_length
        self.return_task_ids = return_task_ids

    def _prepare_instruction(self, prompt_text: str, image: Image.Image):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            do_resize=True,
        )
        instruction = {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"][0],
        }
        return instruction

    def __call__(self, batch: List[Dict]) -> Dict[str, "torch.Tensor"]:
        import torch

        processed = []
        for sample in batch:
            image = Image.open(sample["image_path"]).convert("RGB")
            instruction = self._prepare_instruction(sample["prompt_text"], image)
            response = self.tokenizer(sample["response_text"], add_special_tokens=False)
            response_ids = response["input_ids"]
            response_attention = response.get("attention_mask", [1] * len(response_ids))
            eos_token = self.tokenizer.eos_token_id
            if eos_token is not None:
                if not response_ids or response_ids[-1] != eos_token:
                    response_ids = response_ids + [eos_token]
                    response_attention = response_attention + [1]
            else:
                response_ids = response_ids + [self.pad_token_id]
                response_attention = response_attention + [1]

            input_ids = instruction["input_ids"] + response_ids
            attention_mask = instruction["attention_mask"] + response_attention
            labels = [-100] * len(instruction["input_ids"]) + response_ids

            if len(input_ids) > self.max_length:
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
                labels = labels[: self.max_length]

            processed.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "pixel_values": instruction["pixel_values"],
                    "image_grid_thw": instruction["image_grid_thw"],
                }
            )

        batch_size = len(processed)
        max_seq_len = max(item["input_ids"].size(0) for item in processed)
        input_ids = torch.full((batch_size, max_seq_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
        labels = torch.full((batch_size, max_seq_len), -100, dtype=torch.long)

        for idx, item in enumerate(processed):
            length = item["input_ids"].size(0)
            input_ids[idx, :length] = item["input_ids"]
            attention_mask[idx, :length] = item["attention_mask"]
            labels[idx, :length] = item["labels"]

        pixel_values = torch.cat([
            item["pixel_values"] if isinstance(item["pixel_values"], torch.Tensor) else torch.tensor(item["pixel_values"], dtype=torch.float32)
            for item in processed
        ], dim=0)
        image_grid_thw = torch.stack([
            item["image_grid_thw"].view(-1) if isinstance(item["image_grid_thw"], torch.Tensor) else torch.tensor(item["image_grid_thw"], dtype=torch.long).view(-1)
            for item in processed
        ], dim=0)

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        if self.return_task_ids:
            model_inputs["task_ids"] = torch.tensor([item["task_id"] for item in batch], dtype=torch.long)
        return model_inputs


class LlavaNextDOSEDataCollator:
    def __init__(self, processor, tokenizer, max_length: int = 4096, system_prompt: str = SYSTEM_PROMPT, return_task_ids: bool = True):
        self.processor = processor
        self.tokenizer = tokenizer
        pad_token = tokenizer.pad_token_id or tokenizer.eos_token_id
        if pad_token is None:
            raise ValueError("pad_token_id and eos_token_id are both None; cannot pad sequences.")
        self.pad_token_id = pad_token
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.return_task_ids = return_task_ids

    def _build_messages(self, prompt_text: str):
        return [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]

    def __call__(self, batch: List[Dict]) -> Dict[str, "torch.Tensor"]:
        import torch

        images = []
        chat_prompts: List[str] = []
        response_payloads: List[Dict[str, List[int]]] = []
        for sample in batch:
            image = Image.open(sample["image_path"]).convert("RGB")
            images.append(image)
            messages = self._build_messages(sample["prompt_text"])
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            chat_prompts.append(prompt)
            response = self.tokenizer(sample["response_text"], add_special_tokens=False)
            response_ids = response.get("input_ids", [])
            response_attention = response.get("attention_mask", [1] * len(response_ids))
            eos_token = self.tokenizer.eos_token_id
            if eos_token is not None and (not response_ids or response_ids[-1] != eos_token):
                response_ids = response_ids + [eos_token]
                response_attention = response_attention + [1]
            elif eos_token is None:
                response_ids = response_ids + [self.pad_token_id]
                response_attention = response_attention + [1]
            response_payloads.append(
                {
                    "ids": response_ids,
                    "attn": response_attention,
                    "task_id": sample["task_id"],
                }
            )

        processor_outputs = self.processor(
            images=images,
            text=chat_prompts,
            return_tensors="pt",
            padding=False,
        )

        batch_input_ids = processor_outputs["input_ids"].tolist()
        batch_attention = processor_outputs["attention_mask"].tolist()

        processed_tensors = []
        for idx, payload in enumerate(response_payloads):
            input_ids = batch_input_ids[idx] + payload["ids"]
            attention_mask = batch_attention[idx] + payload["attn"]
            labels = [-100] * len(batch_input_ids[idx]) + payload["ids"]

            if len(input_ids) > self.max_length:
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
                labels = labels[: self.max_length]

            processed_tensors.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "task_id": payload["task_id"],
                }
            )

        batch_size = len(processed_tensors)
        max_seq_len = max(item["input_ids"].size(0) for item in processed_tensors)
        input_ids = torch.full((batch_size, max_seq_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
        labels = torch.full((batch_size, max_seq_len), -100, dtype=torch.long)

        for idx, item in enumerate(processed_tensors):
            seq_len = item["input_ids"].size(0)
            input_ids[idx, :seq_len] = item["input_ids"]
            attention_mask[idx, :seq_len] = item["attention_mask"]
            labels[idx, :seq_len] = item["labels"]

        pixel_values = processor_outputs["pixel_values"]
        if not isinstance(pixel_values, torch.Tensor):
            pixel_values = torch.tensor(pixel_values, dtype=torch.float32)
        image_sizes = processor_outputs.get("image_sizes")
        if image_sizes is None:
            raise ValueError("Processor outputs must include image_sizes for LlavaNext inputs.")
        if not isinstance(image_sizes, torch.Tensor):
            image_sizes = torch.tensor(image_sizes, dtype=torch.long)

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
        }
        if self.return_task_ids:
            model_inputs["task_ids"] = torch.tensor([item["task_id"] for item in processed_tensors], dtype=torch.long)

        return model_inputs
