# Packaging Notes

Included:

- DOSE method code:
  - `dose/dose.py`
  - `dose/data_utils.py`
  - `scripts/train_qwen_dose.py`
  - `scripts/train_llava_dose.py`
  - `scripts/evaluate_dose_mcq.py`
- DocMSU++ data annotations:
  - full JSONL
  - official train/validation/test splits
  - data-efficiency splits
  - category OOD splits
  - task OOD splits
  - dataset statistics
- `model.jpeg`

Excluded:

- Image binaries. Put them under `data/images/` after downloading separately.
- Baseline code and baseline results.
- Visualization scripts and generated figures.
- Hyperparameter-search scripts and outputs.
- Training logs, W&B runs, checkpoints, and adapter/model weights.
- External converted datasets.
- Annotation/debug/Label Studio helper scripts.

Naming:

- Method naming is normalized to `dose`/`DOSE`.
- Dataset naming is normalized to `DocMSU++`.
- Adapter metadata is saved as `dose_metadata.json`.
