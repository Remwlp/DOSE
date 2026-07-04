# DocMSU++ Data

This directory contains DocMSU++ annotations and split files only. Image binaries are intentionally excluded.

## Files

- `DocMSU++.jsonl`: full annotation file.
- `splits/`: official train/validation/test split.
- `data_efficiency/`: sampled train/test splits for low-resource experiments.
- `ood_category/`: category OOD splits.
- `ood_task/`: task OOD splits.
- `DocMSU++_statistics.json`: dataset statistics.

Each JSONL row contains:

- `id`: sample id.
- `image_id`: image filename.
- `image_url`: relative image filename.
- `text`: article or caption text.
- `question`: sarcasm labels, reasoning, target QA, and object QA annotations.

Place image files in `data/images/`, or pass their location through `--image-root`.
