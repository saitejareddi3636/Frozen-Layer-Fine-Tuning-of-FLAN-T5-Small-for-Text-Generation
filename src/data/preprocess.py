"""Text normalization, filtering, and reproducible splits."""

from __future__ import annotations

import random
import re
from typing import Any

from sklearn.model_selection import train_test_split

from src.config import DataConfig
from src.utils.logging_utils import setup_logging
from src.utils.seed import set_seed

logger = setup_logging(name=__name__)

_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.strip()
    text = _WS_RE.sub(" ", text)
    return text


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", maxsplit=1)[0].strip() or text[:max_chars]


def is_valid_row(inp: str, tgt: str, cfg: DataConfig) -> bool:
    if not inp or not tgt:
        return False
    if len(inp) < cfg.min_input_chars or len(tgt) < cfg.min_target_chars:
        return False
    return True


def preprocess_records(
    records: list[dict[str, str]], cfg: DataConfig
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in records:
        inp = normalize_text(row["input"])
        tgt = normalize_text(row["target"])
        inp = truncate_text(inp, cfg.max_input_chars)
        tgt = truncate_text(tgt, cfg.max_target_chars)
        if not is_valid_row(inp, tgt, cfg):
            continue
        out.append({"input": inp, "target": tgt})
    logger.info("After preprocess: %d rows (from %d)", len(out), len(records))
    return out


def split_train_val_test(
    records: list[dict[str, str]], cfg: DataConfig
) -> dict[str, list[dict[str, str]]]:
    n = len(records)
    if n < 3:
        raise ValueError(f"Need at least 3 rows for train/val/test, got {n}")

    set_seed(cfg.random_seed)

    if n < 20:
        shuffled = list(records)
        rng = random.Random(cfg.random_seed)
        rng.shuffle(shuffled)
        splits = {
            "train": shuffled[:-2],
            "validation": [shuffled[-2]],
            "test": [shuffled[-1]],
        }
        logger.info(
            "Split sizes (small-n) train=%d val=%d test=%d",
            len(splits["train"]),
            len(splits["validation"]),
            len(splits["test"]),
        )
        return splits

    indices = list(range(n))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(cfg.val_ratio + cfg.test_ratio),
        random_state=cfg.random_seed,
    )

    rel_test = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    temp_records_idx = list(range(len(temp_idx)))
    val_idx_rel, test_idx_rel = train_test_split(
        temp_records_idx,
        test_size=rel_test,
        random_state=cfg.random_seed,
    )

    val_idx = [temp_idx[i] for i in val_idx_rel]
    test_idx = [temp_idx[i] for i in test_idx_rel]

    def take(idxs: list[int]) -> list[dict[str, str]]:
        return [records[i] for i in sorted(idxs)]

    splits = {
        "train": take(train_idx),
        "validation": take(val_idx),
        "test": take(test_idx),
    }
    logger.info(
        "Split sizes train=%d val=%d test=%d",
        len(splits["train"]),
        len(splits["validation"]),
        len(splits["test"]),
    )
    return splits


def records_to_hf_dataset(splits: dict[str, list[dict[str, str]]]) -> Any:
    from datasets import Dataset, DatasetDict

    return DatasetDict(
        {
            k: Dataset.from_list(v) if v else Dataset.from_dict({"input": [], "target": []})
            for k, v in splits.items()
        }
    )
