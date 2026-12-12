import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import groupby
import json
import math
from operator import itemgetter
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from prepare_data import ROOT


MODEL_NAME = "cointegrated/rubert-tiny2"
MODEL_DIR = ROOT / "models" / "rubert-tiny2"
BUYER_ONLY_MODEL_DIR = ROOT / "models" / "rubert-tiny2-buyer-only"
BUYER_ONLY_BASELINE = 0.7548
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def resolve_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def latest_saved_run():
    return max((path.parent for path in MODEL_DIR.glob("*/metrics.json")), default=None)


def load_saved_run(run, device):
    with (run / "metrics.json").open(encoding="utf-8") as file:
        settings = argparse.Namespace(**json.load(file))
    tokenizer = AutoTokenizer.from_pretrained(run, use_fast=True)
    tokenizer.padding_side = "right"
    model = AutoModelForQuestionAnswering.from_pretrained(run).to(device)
    return model, tokenizer, settings


def read_chats(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def split_train(chats, seed):
    strata = defaultdict(list)
    seen = set()
    for chat in chats:
        chat_id = chat["chat_id"]
        if chat_id not in seen:
            strata[chat["vertical"], chat["target"] != NONE].append(chat_id)
            seen.add(chat_id)

    rng = random.Random(seed)
    calibration_ids = {
        chat_id
        for ids in strata.values()
        for chat_id in rng.sample(ids, round(0.2 * len(ids)))
    }
    fit = [chat for chat in chats if chat["chat_id"] not in calibration_ids]
    calibration = [chat for chat in chats if chat["chat_id"] in calibration_ids]
    return fit, calibration


def answer_tokens(offsets, start, end):
    if start is None or end is None:
        return None
    first = next((i for i, (a, b) in enumerate(offsets) if a == start and b > a), None)
    if first is None:
        return None
    last = next((i for i, (a, b) in enumerate(offsets) if i >= first and b == end and b > a), None)
    return (first, last) if last is not None else None


def tokenize_chats(chats, tokenizer, args, with_labels=False, *, buyer_only=False):
    windows = []
    aligned = set()
    for batch_start in range(0, len(chats), 128):
        batch = chats[batch_start:batch_start + 128]
        encoded = tokenizer(
            [chat["context"] for chat in batch],
            truncation=True,
            max_length=args.max_length,
            stride=args.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_token_type_ids=False,
        )
        for i, sample in enumerate(encoded["overflow_to_sample_mapping"]):
            chat_index = batch_start + sample
            chat = chats[chat_index]
            input_ids = encoded["input_ids"][i]
            offsets = encoded["offset_mapping"][i]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            window = {
                "chat_index": chat_index,
                "input_ids": input_ids,
                "attention_mask": encoded["attention_mask"][i],
                "offsets": offsets,
                "cls_index": cls_index,
            }
            if with_labels:
                span = answer_tokens(offsets, chat["answer_start"], chat["answer_end"])
                if buyer_only:
                    turns = buyer_token_turns(offsets, chat["buyer_spans"])
                    window["buyer_turns"] = turns
                    if span is not None and (turns[span[0]] == 0 or turns[span[0]] != turns[span[1]]):
                        span = None
                if span is not None and span[1] - span[0] + 1 <= args.max_answer_tokens:
                    aligned.add(chat_index)
                    window["start_positions"], window["end_positions"] = span
                else:
                    window["start_positions"] = window["end_positions"] = cls_index
            windows.append(window)

    if with_labels:
        skipped = {i for i, chat in enumerate(chats) if chat["target"] != NONE and i not in aligned}
        windows = [window for window in windows if window["chat_index"] not in skipped]
        print(f"Training windows: {len(windows)}. Gold spans unavailable: {len(skipped)} chats.", flush=True)
    return windows


def pad_windows(tokenizer, windows, device):
    inputs = tokenizer.pad(
        [{key: window[key] for key in ("input_ids", "attention_mask")} for window in windows],
        return_tensors="pt",
    )
    return inputs.to(device)


def buyer_boundary_mask(window, length):
    turns = window["buyer_turns"]
    allowed = [turn != 0 or index == window["cls_index"] for index, turn in enumerate(turns)]
    return allowed + [False] * (length - len(turns))


def buyer_span_loss(model, inputs, labels, batch):
    output = model(**inputs)
    length = output.start_logits.shape[1]
    allowed = torch.tensor(
        [buyer_boundary_mask(window, length) for window in batch],
        dtype=torch.bool,
        device=output.start_logits.device,
    )
    start_logits = output.start_logits.masked_fill(~allowed, -math.inf)
    end_logits = output.end_logits.masked_fill(~allowed, -math.inf)
    start_loss = torch.nn.functional.cross_entropy(start_logits, labels["start_positions"])
    end_loss = torch.nn.functional.cross_entropy(end_logits, labels["end_positions"])
    return (start_loss + end_loss) / 2


def train_model(chats, tokenizer, args, device, *, buyer_only=False):
    torch.manual_seed(args.seed)
    windows = tokenize_chats(chats, tokenizer, args, with_labels=True, buyer_only=buyer_only)
    if not windows:
        raise ValueError("No training windows with usable labels.")
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(
        windows,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=list,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            inputs = pad_windows(tokenizer, batch, device)
            labels = {
                key: torch.tensor([window[key] for window in batch], device=device)
                for key in ("start_positions", "end_positions")
            }
            optimizer.zero_grad(set_to_none=True)
            loss = buyer_span_loss(model, inputs, labels, batch) if buyer_only else model(**inputs, **labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if step % 200 == 0:
                print(f"  Epoch {epoch + 1}: {step}/{len(loader)} batches", flush=True)
        print(f"Epoch {epoch + 1}/{args.epochs}: loss {total_loss / len(loader):.4f}", flush=True)
    return model


def buyer_token_turns(offsets, buyer_spans):
    starts = [start for start, _ in buyer_spans]
    turns = []
    for start, end in offsets:
        index = bisect_right(starts, start) - 1
        inside = index >= 0 and start < end <= buyer_spans[index][1]
        turns.append(index + 1 if inside else 0)
    return turns


@torch.inference_mode()
def predict_chats(model, chats, tokenizer, args, device, *, buyer_only=False):
    model.eval()
    windows = tokenize_chats(chats, tokenizer, args)
    best = [(None, -math.inf) for _ in chats]
    for start in range(0, len(windows), args.batch_size):
        batch = windows[start:start + args.batch_size]
        output = model(**pad_windows(tokenizer, batch, device))
        length = output.start_logits.shape[1]
        valid = torch.tensor(
            [
                [b > a for a, b in window["offsets"]] + [False] * (length - len(window["offsets"]))
                for window in batch
            ],
            dtype=torch.bool,
            device=device,
        )
        positions = torch.arange(length, device=device)
        span_lengths = positions[None, :] - positions[:, None] + 1
        allowed = (span_lengths > 0) & (span_lengths <= args.max_answer_tokens)
        allowed = allowed & valid[:, :, None] & valid[:, None, :]
        if buyer_only:
            turns = [
                buyer_token_turns(window["offsets"], chats[window["chat_index"]]["buyer_spans"])
                + [0] * (length - len(window["offsets"]))
                for window in batch
            ]
            turns = torch.tensor(turns, device=device)
            # Both boundaries must be within the same buyer message.
            allowed = allowed & (turns[:, :, None] != 0) & (turns[:, :, None] == turns[:, None, :])
        scores = output.start_logits[:, :, None] + output.end_logits[:, None, :]
        scores = scores.masked_fill(~allowed, -math.inf)
        span_scores, spans = scores.flatten(1).max(dim=1)
        rows = torch.arange(len(batch), device=device)
        cls = torch.tensor([window["cls_index"] for window in batch], device=device)
        null_scores = output.start_logits[rows, cls] + output.end_logits[rows, cls]

        # Compare each span with NONE within its own window, then keep the strongest margin per chat.
        for window, span, margin in zip(batch, spans.tolist(), (span_scores - null_scores).tolist()):
            chat_index = window["chat_index"]
            if margin <= best[chat_index][1]:
                continue
            first, last = divmod(span, length)
            offsets = window["offsets"]
            text = chats[chat_index]["context"][offsets[first][0]:offsets[last][1]]
            if text != NONE:
                best[chat_index] = text, margin
    return best


def f1_by_vertical(targets, predicted, exact, verticals=VERTICALS):
    return {
        vertical: 2 * exact[vertical] / (targets[vertical] + predicted[vertical])
        if targets[vertical] + predicted[vertical] else 0.0
        for vertical in verticals
    }


def macro_f1(scores):
    return sum(scores.values()) / len(scores)


def pick_threshold(chats, best, verticals=VERTICALS):
    targets = Counter(chat["vertical"] for chat in chats if chat["target"] != NONE)
    scored = sorted(
        (
            (margin, chat["vertical"], text == chat["target"])
            for chat, (text, margin) in zip(chats, best, strict=True)
            if text is not None
        ),
        reverse=True,
    )
    predicted, exact = Counter(), Counter()
    threshold, best_score = math.inf, 0.0
    for margin, tied in groupby(scored, key=itemgetter(0)):
        for _, vertical, correct in tied:
            predicted[vertical] += 1
            exact[vertical] += correct
        score = macro_f1(f1_by_vertical(targets, predicted, exact, verticals))
        if score > best_score:
            threshold, best_score = margin, score
    return threshold


def evaluate(chats, best, threshold, *, thresholds_by_vertical=None):
    targets = Counter(chat["vertical"] for chat in chats if chat["target"] != NONE)
    predicted, exact = Counter(), Counter()
    thresholds_by_vertical = thresholds_by_vertical or {}
    for chat, (text, margin) in zip(chats, best, strict=True):
        vertical = chat["vertical"]
        if text is not None and margin >= thresholds_by_vertical.get(vertical, threshold):
            predicted[vertical] += 1
            exact[vertical] += text == chat["target"]
    return f1_by_vertical(targets, predicted, exact)


def save_run(model, tokenizer, args, threshold, rows, scores):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    report = {
        "base_model": args.model,
        "buyer_only_training": args.buyer_only,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "none_threshold": threshold if math.isfinite(threshold) else "inf",
        "max_length": args.max_length,
        "stride": args.stride,
        "max_answer_tokens": args.max_answer_tokens,
        "val_rows": dict(rows),
        "val_f1": scores,
        "val_macro_f1": macro_f1(scores),
    }
    if args.buyer_only:
        report["reference_val_macro_f1"] = BUYER_ONLY_BASELINE
        report["val_macro_f1_delta"] = macro_f1(scores) - BUYER_ONLY_BASELINE
    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        artifact = Path(temp_dir) / "model"
        model.save_pretrained(artifact)
        tokenizer.save_pretrained(artifact)
        (artifact / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        artifact.rename(run)
    return run


def main(args):
    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast or tokenizer.cls_token_id is None:
        raise ValueError("A fast BERT tokenizer with a CLS token is required.")
    if not 0 <= args.stride < args.max_length - tokenizer.num_special_tokens_to_add():
        raise ValueError("--stride must be smaller than the window's usable token count.")
    if args.max_length > tokenizer.model_max_length:
        raise ValueError("--max-length exceeds the tokenizer's maximum length.")
    tokenizer.padding_side = "right"

    train = read_chats(args.data_dir / "train.jsonl")
    val = read_chats(args.data_dir / "val.jsonl")
    if args.buyer_only and any("buyer_spans" not in chat for split in (train, val) for chat in split):
        raise ValueError("Buyer message boundaries are missing. Run rubert_tiny2/prepare_data.py first.")
    fit, calibration = split_train(train, args.seed)
    if args.buyer_only:
        print("Buyer-only boundaries in training and decoding. Seller messages remain in the input.", flush=True)
    print(f"Device: {device}. Calibration split: {len(fit)} fit / {len(calibration)} threshold chats.", flush=True)
    calibration_model = train_model(fit, tokenizer, args, device, buyer_only=args.buyer_only)
    calibration_predictions = predict_chats(
        calibration_model, calibration, tokenizer, args, device, buyer_only=args.buyer_only
    )
    threshold = pick_threshold(calibration, calibration_predictions)
    print(f"Threshold for NONE: {threshold}", flush=True)
    del calibration_model

    print(f"Training a fresh model on all {len(train)} train chats.", flush=True)
    model = train_model(train, tokenizer, args, device, buyer_only=args.buyer_only)
    val_predictions = predict_chats(model, val, tokenizer, args, device, buyer_only=args.buyer_only)
    scores = evaluate(val, val_predictions, threshold)
    rows = Counter(chat["vertical"] for chat in val)

    print(f"{'Vertical':<12} {'Rows':>5} {'F1':>7}")
    for vertical in VERTICALS:
        print(f"{vertical:<12} {rows[vertical]:5} {scores[vertical]:7.2%}")
    print(f"Macro F1: {macro_f1(scores):.2%}")
    if args.buyer_only:
        delta = 100 * (macro_f1(scores) - BUYER_ONLY_BASELINE)
        print(f"Delta vs buyer-only decoding baseline ({BUYER_ONLY_BASELINE:.2%}): {delta:+.2f} pp")
    print(f"Saved model: {save_run(model, tokenizer, args, threshold, rows, scores)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune RuBERT on price spans and evaluate on val.")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "rubert_tiny2" / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--max-answer-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--buyer-only", action="store_true", help="Restrict answer boundaries to buyer messages.")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = BUYER_ONLY_MODEL_DIR if args.buyer_only else MODEL_DIR
    if min(args.epochs, args.batch_size, args.max_answer_tokens) < 1:
        parser.error("--epochs, --batch-size, and --max-answer-tokens must be positive")
    main(args)
