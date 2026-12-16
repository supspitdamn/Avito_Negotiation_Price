import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

from catboost import CatBoostClassifier, CatBoostRanker
import torch
from transformers import Adafactor, AutoModelForSequenceClassification, AutoTokenizer

from evaluate_full_val import print_result
from predict_hybrid import read_test_ids, write_answers
from train_none_classifier import NULL_FEATURES, chat_table
from train_ranker import CONTEXT_FEATURES
from train_reranker import NONE, ROOT, best_rows, read_candidates

sys.path.insert(0, str(ROOT / "rubert_tiny2"))
from prepare_data import read_source_chats


def load_split(source, candidates_path):
    chats = list(read_source_chats(source))
    by_id = defaultdict(list)
    for chat in chats:
        by_id[chat["chat_id"]].append(chat)
    candidates = read_candidates(candidates_path)
    groups = []
    matched_rows = set()
    for _, rows in candidates.groupby("candidate_group_id", sort=False):
        first = rows.iloc[0]
        spans = list(rows.itertuples())

        def matches(chat):
            context = chat["context"]
            return (
                chat["vertical"] == first.vertical and chat.get("target", "") == first.target
                and all(
                    0 <= span.start_char < span.end_char <= len(context)
                    and context[span.start_char:span.end_char] == span.candidate
                    and any(a <= span.start_char < span.end_char <= b
                            for a, b in chat["buyer_spans"])
                    for span in spans
                )
            )

        matches_by_offset = [
            chat for chat in by_id[first.chat_id]
            if chat["dialogue_row"] not in matched_rows and matches(chat)
        ]
        if not matches_by_offset or any(
            chat["context"] != matches_by_offset[0]["context"] for chat in matches_by_offset
        ):
            raise ValueError(f"Cannot uniquely align candidates for chat {first.chat_id!r}.")
        chat = matches_by_offset[0]
        matched_rows.add(chat["dialogue_row"])
        groups.append((chat, spans))
    return chats, candidates, groups


def encode_groups(groups, tokenizer, max_length, progress=False):
    start_marker, end_marker = tokenizer.convert_tokens_to_ids(["[PRICE]", "[/PRICE]"])
    budget = max_length - tokenizer.num_special_tokens_to_add() - 2
    encoded = []
    for index, (chat, spans) in enumerate(groups, start=1):
        context = chat["context"]
        header, _, dialogue = context.partition("\n")
        header_ids = tokenizer.encode(header + "\n", add_special_tokens=False)
        inputs = []
        for span in spans:
            start = span.start_char - len(header) - 1
            end = span.end_char - len(header) - 1
            left, price, right = tokenizer(
                [dialogue[:start], span.candidate, dialogue[end:]], add_special_tokens=False
            )["input_ids"]
            remaining = budget - len(price) - len(header_ids)
            if remaining < 0:
                raise ValueError("Increase --max-length to fit the marked candidate.")
            left_size = min(len(left), max(remaining // 2, remaining - len(right)))
            ids = [
                *header_ids, *left[len(left) - left_size:], start_marker, *price,
                end_marker, *right[:remaining - left_size],
            ]
            inputs.append(tokenizer.build_inputs_with_special_tokens(ids))
        encoded.append((inputs, [bool(span.label) for span in spans]))
        if progress and (index % 250 == 0 or index == len(groups)):
            print(f"Tokenized validation groups: {index}/{len(groups)}", flush=True)
    return encoded


def batches(groups, batch_size):
    for start in range(0, len(groups), batch_size):
        yield groups[start:start + batch_size]


def forward(model, tokenizer, batch, device):
    inputs = tokenizer.pad(
        {"input_ids": [ids for group, _ in batch for ids in group]},
        return_attention_mask=True, return_tensors="pt",
    ).to(device)
    scores = model(**inputs).logits.squeeze(-1).float()
    return scores.split([len(group) for group, _ in batch])


def train(model, tokenizer, examples, args, device):
    if not examples:
        raise ValueError("No training groups with both a gold span and a negative candidate.")
    optimizer = Adafactor(
        model.parameters(), lr=args.learning_rate, relative_step=False,
        scale_parameter=False, weight_decay=0.01,
    )
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(examples)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, batch in enumerate(batches(examples, args.batch_size), start=1):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                scores = forward(model, tokenizer, batch, device)
                losses = []
                for logits, (_, labels) in zip(scores, batch, strict=True):
                    mask = torch.tensor(labels, device=device)
                    losses.append(logits.logsumexp(0) - logits[mask].logsumexp(0))
                loss = torch.stack(losses).sum()
            loss.backward()
            loss_sum += loss.item()
            if step % args.accumulation == 0 or step * args.batch_size >= len(examples):
                count = min(
                    args.batch_size * args.accumulation,
                    len(examples) - ((step - 1) // args.accumulation)
                    * args.accumulation * args.batch_size,
                )
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(count)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                print(f"Epoch {epoch + 1}, batch {step}", flush=True)
        print(f"Epoch {epoch + 1}: loss={loss_sum / len(examples):.4f}", flush=True)


@torch.inference_mode()
def score_groups(model, tokenizer, encoded, args, device):
    model.eval()
    scores = []
    print(f"Scoring {len(encoded)} candidate groups on {device}.", flush=True)
    for index, batch in enumerate(batches(encoded, args.batch_size)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            batch_scores = forward(model, tokenizer, batch, device)
        for group in batch_scores:
            scores.extend(group.tolist())
        done = index * args.batch_size + len(batch)
        if index == 0 or done // 100 > (done - len(batch)) // 100 or done == len(encoded):
            print(f"Scored candidate groups: {done}/{len(encoded)}", flush=True)
    return scores


def accepted_groups(candidates, args):
    gate = CatBoostClassifier()
    gate.load_model(str(args.none_model))
    thresholds = json.loads(args.none_config.read_text(encoding="utf-8"))["thresholds"]
    top1 = chat_table(candidates)
    probabilities = gate.predict_proba(top1[NULL_FEATURES])[:, 1]
    return {
        row.candidate_group_id for row, probability in zip(
            top1.itertuples(), probabilities, strict=True
        ) if probability >= thresholds[row.vertical]
    }


def evaluate(model, tokenizer, encoded, chats, candidates, groups, args, device):
    import pandas as pd

    candidates["mdeberta_score"] = score_groups(model, tokenizer, encoded, args, device)
    score_columns = ["mdeberta_score"]
    if not args.eval_only:
        ranker = CatBoostRanker()
        ranker.load_model(str(args.ranker_model))
        candidates["catboost_score"] = ranker.predict(candidates[CONTEXT_FEATURES])
        score_columns.insert(0, "catboost_score")
    accepted = accepted_groups(candidates, args)
    source_rows = {spans[0].candidate_group_id: chat["dialogue_row"] for chat, spans in groups}
    answers_by_model = {}
    for name in score_columns:
        selected = best_rows(candidates, name)
        predictions = {
            source_rows[row.candidate_group_id]: row.candidate
            for row in selected.itertuples() if row.candidate_group_id in accepted
        }
        recall = {
            vertical: sum(row.label for row in selected.itertuples() if row.vertical == vertical)
            / max(1, sum(chat["vertical"] == vertical and chat["target"] != NONE for chat in chats))
            for vertical in sorted({chat["vertical"] for chat in chats})
        }
        print(f"{name} Recall@1 before PRICE/NONE: {recall}")
        answers = pd.DataFrame([
            dict(vertical=chat["vertical"], target=chat["target"],
                 prediction=predictions.get(chat["dialogue_row"], NONE))
            for chat in chats
        ])
        answers_by_model[name] = answers
        _, macro_f1 = print_result(name, answers)
    if args.eval_only:
        print(f"Delta vs logged CatBoost macro-F1 (82.28%): {(macro_f1 - 0.8228) * 100:+.2f} pp")
        return
    baseline = answers_by_model["catboost_score"]
    experimental = answers_by_model["mdeberta_score"]
    positive = baseline["target"].ne(NONE)
    correct_before = positive & baseline["prediction"].eq(baseline["target"])
    correct_after = positive & experimental["prediction"].eq(experimental["target"])
    print(f"Recovered exact prices: {(~correct_before & correct_after).sum()}")
    print(f"Regressed exact prices: {(correct_before & ~correct_after).sum()}")


def main(args):
    if args.predict:
        paths = [args.test, args.test_candidates, args.none_model, args.none_config,
                 args.output / "config.json"]
    else:
        paths = [] if args.eval_only else [args.train, args.train_chats]
    if not args.train_only and not args.predict:
        paths.extend((args.val, args.val_chats, args.none_model, args.none_config))
        if not args.eval_only:
            paths.append(args.ranker_model)
    if args.eval_only:
        paths.append(args.output / "config.json")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))
    if not (args.eval_only or args.predict) and args.output.exists():
        raise SystemExit(f"Use a new --output directory: {args.output}")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise SystemExit("--bf16 requires a CUDA device with bfloat16 support.")
    if args.predict:
        chat_ids = read_test_ids(args.test)
        _, candidates, groups = load_split(args.test, args.test_candidates)
        if candidates["target"].ne("").any() or candidates.loc[candidates["rank"].eq(1), "chat_id"].duplicated().any():
            raise ValueError("Expected unlabeled test candidates with one group per chat.")
        tokenizer = AutoTokenizer.from_pretrained(args.output, use_fast=False)
        encoded = encode_groups(groups, tokenizer, args.max_length)
        model = AutoModelForSequenceClassification.from_pretrained(args.output).to(device)
        candidates["mdeberta_score"] = score_groups(model, tokenizer, encoded, args, device)
        accepted = accepted_groups(candidates, args)
        selected = best_rows(candidates, "mdeberta_score")
        predictions = {
            row.chat_id: row.candidate for row in selected.itertuples()
            if row.candidate_group_id in accepted
        }
        write_answers(args.answer, chat_ids, predictions)
        print(f"Saved {len(chat_ids)} answers ({len(predictions)} prices) to {args.answer}")
        return
    if args.eval_only:
        print(f"Reading validation candidates: {args.val}", flush=True)
        chats, candidates, groups = load_split(args.val_chats, args.val)
        print(f"Loading tokenizer: {args.output}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.output, use_fast=False)
        print(f"Tokenizing {len(groups)} validation groups.", flush=True)
        encoded = encode_groups(groups, tokenizer, args.max_length, progress=True)
        print(f"Loading model: {args.output} (device: {device})", flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(args.output).to(device)
        evaluate(model, tokenizer, encoded, chats, candidates, groups, args, device)
        return
    _, _, train_groups = load_split(args.train_chats, args.train)
    # mDeBERTa ships a binary SentencePiece model, so use its native tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[PRICE]", "[/PRICE]"]})
    examples = encode_groups(
        [(chat, spans) for chat, spans in train_groups
         if any(span.label for span in spans) and not all(span.label for span in spans)],
        tokenizer, args.max_length,
    )
    print(f"Training groups: {len(examples)} / {len(train_groups)}", flush=True)
    if not args.train_only:
        chats, candidates, val_groups = load_split(args.val_chats, args.val)
        val = encode_groups(val_groups, tokenizer, args.max_length)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    # DeBERTa shares relative-position embeddings across checkpointed layers.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    train(model, tokenizer, examples, args, device)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved mDeBERTa reranker to {args.output}")
    if not args.train_only:
        evaluate(model, tokenizer, val, chats, candidates, val_groups, args, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an mDeBERTa reranker on RuBERT OOF spans.")
    parser.add_argument("--model", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--train", type=Path, default=ROOT / "encoder_catboost/train_oof_candidates.csv")
    parser.add_argument("--val", type=Path, default=ROOT / "encoder_catboost/val_candidates.csv")
    parser.add_argument("--train-chats", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--val-chats", type=Path, default=ROOT / "data/val.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--test-candidates", type=Path, default=ROOT / "encoder_catboost/test_candidates.csv")
    parser.add_argument("--answer", type=Path, default=ROOT / "answer.csv")
    parser.add_argument("--ranker-model", type=Path, default=ROOT / "models/encoder-catboost-ranker.cbm")
    parser.add_argument("--none-model", type=Path, default=ROOT / "models/encoder-catboost-none-classifier.cbm")
    parser.add_argument("--none-config", type=Path, default=ROOT / "models/encoder-catboost-none-classifier.json")
    parser.add_argument("--output", type=Path, default=ROOT / "models/mdeberta-reranker")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="Groups per forward pass.")
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true",
                        help="Train and save the reranker without validation or CatBoost inputs.")
    modes.add_argument("--eval-only", action="store_true",
                       help="Evaluate the saved checkpoint in --output against the logged baseline.")
    modes.add_argument("--predict", action="store_true",
                       help="Use the saved checkpoint in --output to write test answers.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation) < 1 or args.max_length < 16:
        parser.error("Use positive training sizes and --max-length at least 16.")
    main(args)
