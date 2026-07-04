# DOSE

Official repository for the ACL 2026 paper:

**Two Streams, One Sarcasm: Orthogonal Expert Tuning for Holistic Multimodal Sarcasm Understanding**

This repository contains the DOSE method implementation and the DocMSU++ annotation release for holistic multimodal sarcasm understanding.

![DOSE model overview](model.jpeg)

## What Is Included

- DOSE adapter implementation for multimodal LLM tuning.
- Qwen3-VL and LLaVA-NeXT training entrypoints.
- MCQ-style evaluation script for sarcasm subtasks.
- DocMSU++ JSONL annotations and derived splits.
- The model overview figure used by the paper.

The repository intentionally excludes raw images, pretrained checkpoints, adapter weights, logs, baseline implementations, visualization scripts, and hyperparameter-search outputs.

## Repository Layout

```text
.
├── data/
│   ├── DocMSU++.jsonl
│   ├── DocMSU++_statistics.json
│   ├── splits/
│   ├── data_efficiency/
│   ├── ood_category/
│   └── ood_task/
├── dose/
│   ├── data_utils.py
│   └── dose.py
├── scripts/
│   ├── train_qwen_dose.py
│   ├── train_llava_dose.py
│   └── evaluate_dose_mcq.py
├── model.jpeg
└── requirements.txt
```

## DocMSU++

DocMSU++ extends DocMSU with holistic multimodal sarcasm annotations and task-specific question-answer formats. Each JSONL sample contains:

- `id`: sample id.
- `image_id` and `image_url`: relative image filename.
- `text`: article or caption text.
- `question`: sarcasm labels, reasoning, target QA, and object QA annotations.

Images are not included in this repository. Download the corresponding image files separately and place them under `data/images/`, or pass their location with `--image-root`.

The original DocMSU project is available at: https://github.com/fesvhtr/DocMSU

## Install

```bash
pip install -r requirements.txt
```

## Train

Qwen3-VL:

```bash
python scripts/train_qwen_dose.py \
  --model-name Qwen/Qwen3-VL-8B \
  --train-file data/splits/train.jsonl \
  --eval-file data/splits/val.jsonl \
  --image-root data/images \
  --output-dir outputs/qwen_dose
```

LLaVA-NeXT:

```bash
python scripts/train_llava_dose.py \
  --model-name llava-hf/llava-v1.6-vicuna-7b-hf \
  --train-file data/splits/train.jsonl \
  --eval-file data/splits/val.jsonl \
  --image-root data/images \
  --output-dir outputs/llava_dose
```

## Evaluate

```bash
python scripts/evaluate_dose_mcq.py \
  --data-path data/splits/test.jsonl \
  --model-path outputs/qwen_dose \
  --base-model-path Qwen/Qwen3-VL-8B \
  --image-root data/images \
  --output-dir outputs/qwen_dose_eval
```

The evaluation script expects `adapter_model.safetensors` and `dose_metadata.json` in `--model-path`.

## Citation

Citation information will be added after the ACL 2026 proceedings are available.
