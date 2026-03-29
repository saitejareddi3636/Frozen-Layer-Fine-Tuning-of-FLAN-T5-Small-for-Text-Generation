# Frozen-Layer Fine-Tuning: FLAN-T5-Small (CPU)

Portfolio-style project for **instruction-style, CPU-friendly fine-tuning** of [`google/flan-t5-small`](https://huggingface.co/google/flan-t5-small): most weights stay frozen; only a small subset (configurable) is trained on a compact summarization or FAQ-style task. The repo compares the **base** checkpoint against a **partially fine-tuned** checkpoint using automatic ROUGE metrics, side-by-side CSV exports, and an optional manual scoring sheet.

## Why CPU-efficient fine-tuning matters

Full fine-tuning of sequence-to-sequence models is memory- and compute-heavy. Many practitioners only have a CPU laptop or shared CPU nodes. **Freezing most layers** reduces trainable parameters and activation storage while still allowing the model to adapt task-specific behavior through the language modeling head and (optionally) the last transformer blocks. The tradeoff is **capacity**: with fewer trainable parameters, you may see smaller gains than full fine-tuning, but runs remain practical on modest hardware.

## Architecture

| Path | Role |
|------|------|
| `src/config.py` | Central `ProjectConfig`: paths, data, model, prompt, training, **inference** |
| `src/data/` | Hugging Face / JSONL loading (`local_dataset`, FAQ vs flat), preprocessing, splits, prompt templates |
| `src/modeling/` | Model loading, freezing strategies, trainable-parameter reports |
| `src/training/` | `Seq2SeqTrainer`, ROUGE (+ optional BLEU), metrics export |
| `src/evaluation/` | Base vs fine-tuned ROUGE comparison, CSV samples, human-eval template |
| `src/inference/` | `predict()` with lazy model cache |
| `src/api/` | FastAPI: `GET /health`, `POST /predict` |
| `scripts/` | `run_train`, `run_compare`, `run_samples`, `run_api` (run from repo root) |
| `artifacts/` | Models, reports, figures (large checkpoints are gitignored) |

## Freezing strategies

| Strategy | Typically trainable (T5 / FLAN-T5) |
|----------|-------------------------------------|
| `lm_head_only` | `lm_head` (note: T5 often **ties** `lm_head` with `shared` embeddings) |
| `last_decoder` | Last decoder block, `decoder.final_layer_norm`, `lm_head` |
| `last_encoder_decoder` | Last encoder block, last decoder block, `final_layer_norm`, `lm_head` |

Trainable counts are written to `artifacts/reports/trainable_params.json` (and mirrored under the run directory during training).

## Data

- **Hugging Face:** defaults to **SAMSum** (`samsum`) with `hf_max_samples` to cap size for CPU runs.
- **Local JSONL** is resolved in `src/data/local_dataset.py` so you can point at a new file and column layout **without editing the training pipeline**—`train.py` still only calls `load_raw_records`.

### Flat JSONL (`local_layout: flat`, default)

One object per line; two columns map to seq2seq `input` and `target`. Configure `jsonl_input_key` / `jsonl_target_key` (defaults: `input`, `target`). Example: `data/raw/sample_faq.jsonl`.

### FAQ-style JSONL (`local_layout: faq`)

Rows use separate fields (e.g. `question`, `answer`, optional `context`). The loader builds the model’s `input` string and sets `target` to the answer. Configure `faq_question_key`, `faq_answer_key`, optional `faq_context_key` (or set `faq_context_key` to `None` / use `--faq-no-context` when there is no context column). Optional `faq_input_template` is a Python `str.format` string: placeholders include each JSON field plus `question`, `answer`, and `context`. Example: `data/raw/sample_faq_columns.jsonl`.

Shared CLI flags live in `src/data/cli.py` (`add_local_dataset_args` / `apply_local_dataset_cli`) and are wired into `run_train.py`, `run_compare.py`, and `run_samples.py`.

Preprocessing normalizes whitespace, truncates safely, drops invalid rows, and splits **train / validation / test** with a fixed seed. For fewer than 20 rows, a deterministic small-`n` split reserves one example each for validation and test.

## Setup (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run CLI entrypoints from the **repository root** (scripts prepend the repo to `sys.path`). Optional:

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

## Training

```bash
python scripts/run_train.py \
  --data-source huggingface \
  --hf-max-samples 2000 \
  --freezing-strategy last_decoder \
  --output-dir artifacts/models/my_run
```

Key CPU-oriented defaults live in `TrainingConfig` (`per_device_*_batch_size`, `max_input_length`, `max_target_length`, epochs). Outputs include `training_config.json`, `metrics.json`, `trainable_params.json`, and the saved model + tokenizer.

## Comparing base vs fine-tuned (ROUGE)

Uses the **same** eval split and prompt formatting for both models, then aggregates ROUGE with `evaluate` + `rouge-score` (same spirit as training eval).

```bash
python scripts/run_compare.py \
  --split test \
  --max-samples 50 \
  --finetuned-path artifacts/models/finetuned_run
```

Writes `artifacts/reports/model_comparison.json` (override with `--output-json`). The file includes `rouge_base`, `rouge_finetuned`, per-metric **deltas**, and a short `samples_preview`.

## Side-by-side CSV and human evaluation

```bash
python scripts/run_samples.py \
  --split test \
  --max-samples 30 \
  --finetuned-path artifacts/models/finetuned_run \
  --output-csv artifacts/reports/samples_comparison.csv \
  --human-eval-csv artifacts/reports/human_eval_template.csv
```

- **`samples_comparison.csv`:** `input`, `reference`, `base_output`, `finetuned_output`
- **`human_eval_template.csv`:** same text columns plus empty columns for `base_correctness`, `tuned_correctness`, `base_completeness`, `tuned_completeness`, `notes`

You can also build an empty template programmatically via `src.evaluation.human_eval_template.write_human_eval_template`.

## Inference (`predict`)

`src/inference/predict.predict(text, model_type="finetuned")` formats `text` with the configured prompt template, loads **base** or **fine-tuned** weights once and caches them, and decodes greedily or with beams per `InferenceConfig` (`max_new_tokens`, `num_beams`, `temperature`, `do_sample`).

## HTTP API

```bash
python scripts/run_api.py --host 127.0.0.1 --port 8000
```

- **`GET /health`** → `{"status": "ok"}`
- **`POST /predict`** with JSON body `{"text": "<raw input>", "model_type": "base" | "finetuned"}` → `{"model_type": "...", "generated_text": "..."}`

Requires a valid fine-tuned directory on disk when `model_type` is `finetuned` (same path as `training.output_dir`).

## Tests

```bash
pytest
```

## Tradeoffs (honest summary)

| Benefit | Cost |
|--------|------|
| Lower memory and CPU time | Fewer trainable weights → may cap quality gains |
| Stable base representation | Last-layer / head-only adaptation may underfit complex shifts |
| Reproducible small-data runs | Metrics on tiny splits are noisy—interpret deltas cautiously |

## Sample results

After you train and run `run_compare.py`, paste representative ROUGE deltas and a few qualitative rows from `samples_comparison.csv` here. Example placeholder:

| Metric | Base | Fine-tuned | Δ |
|--------|------|------------|---|
| ROUGE-L | _TBD_ | _TBD_ | _TBD_ |

## Configuration

- **Code defaults:** `src/config.py` (`default_config()`), including `InferenceConfig`.
- **YAML mirror:** `example_config.yaml` (training scripts use argparse; YAML is a reference for overrides).

## License

Use for portfolio or research; respect the licenses of **FLAN-T5**, **datasets** (e.g. SAMSum), and third-party libraries.
