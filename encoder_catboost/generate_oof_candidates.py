import argparse
import csv
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
RUBERT_DIR = ROOT / "rubert_tiny2"
if str(RUBERT_DIR) not in sys.path:
    sys.path.insert(0, str(RUBERT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_candidates import (  # noqa: E402
    BASE_FIELDS,
    CONTEXT_FIELDS,
    candidate_rows,
    predict_topk,
    print_recall,
    write_candidates,
)
from train_rubert import (  # noqa: E402
    MODEL_NAME,
    read_chats,
    resolve_device,
    train_model,
)


def assign_folds(chats, fold_count, seed):
    strata = {}
    for chat in chats:
        key = (chat["vertical"], chat["target"] != "NONE")
        strata.setdefault(key, {}).setdefault(chat["chat_id"], []).append(chat)

    rng = random.Random(seed)
    fold_by_id = {}
    for groups in strata.values():
        chat_ids = list(groups)
        rng.shuffle(chat_ids)
        for index, chat_id in enumerate(chat_ids):
            fold_by_id[chat_id] = index % fold_count
    return fold_by_id


def validate_fold_file(path, expected_chat_ids):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        expected = [*BASE_FIELDS, *CONTEXT_FIELDS]
        if reader.fieldnames != expected:
            raise ValueError(f"Unexpected columns in completed fold file: {path}")
        rows = list(reader)
    actual_chat_ids = {row["chat_id"] for row in rows}
    unexpected = actual_chat_ids.difference(expected_chat_ids)
    missing = expected_chat_ids.difference(actual_chat_ids)
    coverage = len(actual_chat_ids) / len(expected_chat_ids) if expected_chat_ids else 0.0
    # A chat without a valid buyer span legitimately produces no candidate rows.
    # Foreign IDs or low coverage indicate a stale file from another split.
    if unexpected or coverage < 0.95:
        raise ValueError(
            f"Completed fold does not match the current split: {path}. "
            f"Unexpected IDs: {len(unexpected)}, missing IDs: {len(missing)}, "
            f"coverage: {coverage:.2%}. Remove it or run without --resume "
            "to overwrite it."
        )
    return len(rows)


def combine_folds(paths, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [*BASE_FIELDS, *CONTEXT_FIELDS]
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for path in paths:
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != fields:
                    raise ValueError(f"Unexpected columns in fold file: {path}")
                writer.writerows(reader)


def main(args):
    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast or tokenizer.cls_token_id is None:
        raise ValueError("A fast tokenizer with a CLS token is required.")
    tokenizer.padding_side = "right"

    chats = read_chats(args.data_dir / "train.jsonl")
    if args.limit is not None:
        chats = chats[:args.limit]
    if len(chats) < args.folds:
        raise ValueError("The number of chats must be at least the number of folds.")
    fold_by_id = assign_folds(chats, args.folds, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_paths = []

    print(f"Device: {device}. OOF: {len(chats)} chats / {args.folds} folds.")
    for fold in range(args.folds):
        fold_path = args.output_dir / f"fold_{fold}.csv"
        fold_paths.append(fold_path)
        held_out = [chat for chat in chats if fold_by_id[chat["chat_id"]] == fold]
        fit = [chat for chat in chats if fold_by_id[chat["chat_id"]] != fold]

        if args.resume and fold_path.exists():
            rows = validate_fold_file(
                fold_path, {chat["chat_id"] for chat in held_out}
            )
            print(f"Fold {fold + 1}/{args.folds}: reusing {fold_path} ({rows} rows).")
            continue

        print(
            f"Fold {fold + 1}/{args.folds}: {len(fit)} fit / "
            f"{len(held_out)} held-out chats.",
            flush=True,
        )
        model = train_model(fit, tokenizer, args, device)
        predictions = predict_topk(
            model, held_out, tokenizer, args, device, args.top_k
        )
        rows = list(candidate_rows(held_out, predictions))
        write_candidates(fold_path, rows)
        print(f"Fold {fold + 1}: saved {len(rows)} rows to {fold_path}")
        print_recall(held_out, predictions, sorted({1, min(3, args.top_k), args.top_k}))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combine_folds(fold_paths, args.output)
    print(f"Combined OOF candidates: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate out-of-fold RuBERT candidates.")
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "rubert_tiny2" / "data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "encoder_catboost" / "oof_candidates"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "encoder_catboost" / "train_oof_candidates.csv"
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--max-answer-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Use only the first N chats for a smoke test.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(
        args.folds,
        args.top_k,
        args.epochs,
        args.batch_size,
        args.max_answer_tokens,
    ) < 1:
        parser.error("Fold count, top-K and training parameters must be positive")
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.limit is not None and args.limit < args.folds:
        parser.error("--limit must be at least the number of folds")
    main(args)
