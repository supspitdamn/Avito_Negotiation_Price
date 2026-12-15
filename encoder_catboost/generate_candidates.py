import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RUBERT_DIR = ROOT / "rubert_tiny2"
if str(RUBERT_DIR) not in sys.path:
    sys.path.insert(0, str(RUBERT_DIR))

from prepare_data import read_source_chats  # noqa: E402
from train_rubert import (  # noqa: E402
    NONE,
    VERTICALS,
    buyer_token_turns,
    latest_saved_run,
    load_saved_run,
    pad_windows,
    resolve_device,
    tokenize_chats,
)


WORD = re.compile(r"[^\W_]+(?:[-‑][^\W_]+)*", re.UNICODE)
CONTEXT_SIZE = 4
BASE_FIELDS = (
    "chat_id",
    "vertical",
    "target",
    "candidate",
    "label",
    "rank",
    "start_char",
    "end_char",
    "start_token",
    "end_token",
    "start_logit",
    "end_logit",
    "span_score",
    "null_score",
    "margin",
    "gap_to_top1",
    "buyer_message_index",
    "buyer_message_count",
    "is_last_buyer_message",
)
CONTEXT_FIELDS = (
    *(f"left_{index}" for index in range(CONTEXT_SIZE, 0, -1)),
    *(f"right_{index}" for index in range(1, CONTEXT_SIZE + 1)),
)


def local_context(chat, start_char, end_char):
    for buyer_index, (message_start, message_end) in enumerate(chat["buyer_spans"], start=1):
        if message_start <= start_char and end_char <= message_end:
            message = chat["context"][message_start:message_end]
            local_start = start_char - message_start
            local_end = end_char - message_start
            left = WORD.findall(message[:local_start].casefold())
            right = WORD.findall(message[local_end:].casefold())
            left_values = ([""] * CONTEXT_SIZE + left)[-CONTEXT_SIZE:]
            right_values = (right + [""] * CONTEXT_SIZE)[:CONTEXT_SIZE]
            return buyer_index, left_values, right_values
    raise ValueError(f"Candidate {start_char}:{end_char} is outside buyer messages.")


def candidate_record(chat, window, start_token, end_token, start_logit, end_logit, null_score):
    start_char = window["offsets"][start_token][0]
    end_char = window["offsets"][end_token][1]
    candidate = chat["context"][start_char:end_char]
    buyer_index, left, right = local_context(chat, start_char, end_char)
    span_score = start_logit + end_logit
    return {
        "candidate": candidate,
        "start_char": start_char,
        "end_char": end_char,
        "start_token": start_token,
        "end_token": end_token,
        "start_logit": start_logit,
        "end_logit": end_logit,
        "span_score": span_score,
        "null_score": null_score,
        "margin": span_score - null_score,
        "buyer_message_index": buyer_index,
        "buyer_message_count": len(chat["buyer_spans"]),
        "is_last_buyer_message": int(buyer_index == len(chat["buyer_spans"])),
        **dict(zip(CONTEXT_FIELDS, (*left, *right), strict=True)),
    }


@torch.inference_mode()
def predict_topk(model, chats, tokenizer, settings, device, top_k):
    model.eval()
    windows = tokenize_chats(chats, tokenizer, settings)
    by_chat = defaultdict(dict)
    batch_size = settings.batch_size

    for batch_start in range(0, len(windows), batch_size):
        batch = windows[batch_start:batch_start + batch_size]
        output = model(**pad_windows(tokenizer, batch, device))
        sequence_length = output.start_logits.shape[1]
        positions = torch.arange(sequence_length, device=device)
        span_lengths = positions[None, :] - positions[:, None] + 1
        allowed_by_length = (span_lengths > 0) & (span_lengths <= settings.max_answer_tokens)

        for row, window in enumerate(batch):
            chat_index = window["chat_index"]
            chat = chats[chat_index]
            offsets_length = len(window["offsets"])
            turns = buyer_token_turns(window["offsets"], chat["buyer_spans"])
            turns.extend([0] * (sequence_length - offsets_length))
            turns_tensor = torch.tensor(turns, device=device)
            allowed = (
                allowed_by_length
                & (turns_tensor[:, None] != 0)
                & (turns_tensor[:, None] == turns_tensor[None, :])
            )

            scores = output.start_logits[row, :, None] + output.end_logits[row, None, :]
            scores = scores.masked_fill(~allowed, -math.inf)
            flat_scores = scores.flatten()
            valid_count = int(torch.isfinite(flat_scores).sum().item())
            # Extra candidates compensate for duplicates produced by overlapping windows.
            window_k = min(max(top_k * 8, top_k), valid_count)
            if window_k == 0:
                continue

            _, flat_indices = torch.topk(flat_scores, k=window_k)
            cls_index = window["cls_index"]
            null_score = (
                output.start_logits[row, cls_index] + output.end_logits[row, cls_index]
            ).item()
            for flat_index in flat_indices.tolist():
                start_token, end_token = divmod(flat_index, sequence_length)
                record = candidate_record(
                    chat,
                    window,
                    start_token,
                    end_token,
                    output.start_logits[row, start_token].item(),
                    output.end_logits[row, end_token].item(),
                    null_score,
                )
                key = (record["start_char"], record["end_char"])
                previous = by_chat[chat_index].get(key)
                if previous is None or record["margin"] > previous["margin"]:
                    by_chat[chat_index][key] = record

        processed = min(batch_start + len(batch), len(windows))
        if processed % 500 < len(batch) or processed == len(windows):
            print(f"Processed {processed}/{len(windows)} windows", flush=True)

    result = []
    for chat_index in range(len(chats)):
        candidates = sorted(
            by_chat[chat_index].values(), key=lambda item: item["margin"], reverse=True
        )[:top_k]
        result.append(candidates)
    return result


def candidate_rows(chats, predictions):
    for chat, candidates in zip(chats, predictions, strict=True):
        top_margin = candidates[0]["margin"] if candidates else None
        for rank, candidate in enumerate(candidates, start=1):
            yield {
                "chat_id": chat["chat_id"],
                "vertical": chat["vertical"],
                "target": chat.get("target", ""),
                **candidate,
                "label": int(
                    chat.get("target", NONE) != NONE
                    and candidate["candidate"] == chat.get("target")
                ),
                "rank": rank,
                "gap_to_top1": top_margin - candidate["margin"],
            }


def write_candidates(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (*BASE_FIELDS, *CONTEXT_FIELDS)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_recall(chats, predictions, cutoffs):
    positives = Counter()
    hits = {cutoff: Counter() for cutoff in cutoffs}
    for chat, candidates in zip(chats, predictions, strict=True):
        target = chat.get("target", NONE)
        if target == NONE:
            continue
        vertical = chat["vertical"]
        positives[vertical] += 1
        for cutoff in cutoffs:
            hits[cutoff][vertical] += any(
                candidate["candidate"] == target for candidate in candidates[:cutoff]
            )

    header = " ".join(f"Recall@{cutoff:>2}" for cutoff in cutoffs)
    print(f"{'Vertical':<12} {'Gold':>5} {header}")
    for vertical in VERTICALS:
        values = " ".join(
            f"{hits[cutoff][vertical] / positives[vertical]:9.2%}"
            if positives[vertical]
            else f"{0:9.2%}"
            for cutoff in cutoffs
        )
        print(f"{vertical:<12} {positives[vertical]:5d} {values}")


def main(args):
    run_dir = args.run_dir or latest_saved_run()
    if run_dir is None:
        raise SystemExit("No saved RuBERT run found. Pass --run-dir or train the model first.")

    chats = list(read_source_chats(args.input))
    if args.limit is not None:
        chats = chats[:args.limit]
    if not chats:
        raise ValueError("The input contains no chats.")

    device = resolve_device(args.device)
    model, tokenizer, settings = load_saved_run(run_dir, device)
    print(f"Model: {run_dir}. Generating top-{args.top_k} for {len(chats)} chats on {device}.")
    predictions = predict_topk(model, chats, tokenizer, settings, device, args.top_k)
    rows = list(candidate_rows(chats, predictions))
    write_candidates(args.output, rows)
    print(f"Saved {len(rows)} candidate rows to {args.output}")

    if all("target" in chat for chat in chats):
        cutoffs = sorted({1, min(3, args.top_k), args.top_k})
        print_recall(chats, predictions, cutoffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export RuBERT top-K spans for CatBoost.")
    parser.add_argument("--run-dir", type=Path, help="Saved RuBERT run; defaults to latest.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.csv")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "encoder_catboost" / "val_candidates.csv"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Process only the first N chats.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.top_k < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--top-k and --limit must be positive")
    main(args)
