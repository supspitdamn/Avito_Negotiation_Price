import argparse
from collections import Counter
from itertools import groupby
import json
import math
from operator import itemgetter
from pathlib import Path

from catboost import CatBoostClassifier, CatBoostRanker
import pandas as pd

from evaluate_full_val import print_result
from train_ranker import CONTEXT_FEATURES
from train_reranker import (
    CATEGORICAL_FEATURES,
    NONE,
    ROOT,
    VERTICALS,
    best_rows,
    read_candidates,
    split_chat_ids,
)


NULL_CATEGORICAL_FEATURES = [
    "vertical",
    "candidate",
    "left_2",
    "left_1",
    "right_1",
    "right_2",
]
NULL_NUMERIC_FEATURES = [
    "start_logit",
    "end_logit",
    "span_score",
    "null_score",
    "margin",
    "buyer_message_index",
    "buyer_message_count",
    "is_last_buyer_message",
    "candidate_count",
    "second_margin_gap",
    "mean_candidate_margin",
    "minimum_candidate_margin",
]
NULL_FEATURES = [*NULL_CATEGORICAL_FEATURES, *NULL_NUMERIC_FEATURES]


def chat_table(candidates):
    ordered = candidates.sort_values(["candidate_group_id", "rank"])
    top1 = ordered.loc[ordered["rank"].eq(1)].copy()
    grouped = ordered.groupby("candidate_group_id", sort=False)["margin"]
    counts = grouped.size()
    means = grouped.mean()
    minimums = grouped.min()
    second = ordered.loc[ordered["rank"].eq(2)].set_index("candidate_group_id")["margin"]

    top1 = top1.set_index("candidate_group_id", drop=False)
    top1["candidate_count"] = counts
    top1["mean_candidate_margin"] = means
    top1["minimum_candidate_margin"] = minimums
    top1["second_margin_gap"] = top1["margin"] - second.reindex(top1.index).fillna(top1["margin"])
    top1["has_price"] = top1["target"].ne(NONE).astype(int)
    return top1.reset_index(drop=True)


def make_model(args):
    return CatBoostClassifier(
        loss_function="Logloss",
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=8,
        random_seed=args.seed,
        thread_count=args.thread_count,
        allow_writing_files=False,
        verbose=100,
    )


def pick_threshold(rows):
    target_count = int(rows["has_price"].sum())
    scored = sorted(
        zip(rows["price_probability"], rows["has_price"], strict=True),
        reverse=True,
    )
    predicted = exact = 0
    threshold, best_f1 = math.inf, 0.0
    for probability, tied in groupby(scored, key=itemgetter(0)):
        tied = list(tied)
        predicted += len(tied)
        exact += sum(label for _, label in tied)
        denominator = target_count + predicted
        f1 = 2 * exact / denominator if denominator else 0.0
        if f1 > best_f1:
            threshold, best_f1 = probability, f1
    return threshold, best_f1


def threshold_by_vertical(calibration):
    result = {}
    print("Calibrated PRICE/NONE thresholds:")
    for vertical in VERTICALS:
        threshold, f1 = pick_threshold(calibration.loc[calibration["vertical"].eq(vertical)])
        result[vertical] = threshold
        print(f"  {vertical:<12} threshold={threshold:.6f} binary-F1={f1:.2%}")
    return result


def hybrid_answers(candidates, ranker, classifier, thresholds):
    candidates = candidates.copy()
    candidates["ranker_score"] = ranker.predict(candidates[CONTEXT_FEATURES])
    selected = best_rows(candidates, "ranker_score").set_index("candidate_group_id")
    chats = chat_table(candidates).set_index("candidate_group_id")
    chats["price_probability"] = classifier.predict_proba(chats[NULL_FEATURES])[:, 1]
    accepted = pd.Series(
        [
            probability >= thresholds[vertical]
            for probability, vertical in zip(
                chats["price_probability"], chats["vertical"], strict=True
            )
        ],
        index=chats.index,
    )
    answers = selected[["chat_id", "vertical", "target", "candidate"]].copy()
    answers["prediction"] = selected["candidate"].where(accepted, NONE)
    return answers.reset_index()


def main(args):
    train_candidates = read_candidates(args.train)
    if not args.fit_only:
        val_candidates = read_candidates(args.val)
    train_chats = chat_table(train_candidates)
    train_ids, calibration_ids = split_chat_ids(
        train_candidates, args.calibration_size, args.seed + 17
    )
    fit = train_chats.loc[train_chats["chat_id"].isin(train_ids)].copy()
    calibration = train_chats.loc[
        train_chats["chat_id"].isin(calibration_ids)
    ].copy()
    print(
        f"PRICE/NONE calibration: {len(fit)} fit groups / "
        f"{len(calibration)} calibration groups."
    )

    calibration_model = make_model(args)
    calibration_model.fit(
        fit[NULL_FEATURES], fit["has_price"], cat_features=NULL_CATEGORICAL_FEATURES
    )
    calibration["price_probability"] = calibration_model.predict_proba(
        calibration[NULL_FEATURES]
    )[:, 1]
    thresholds = threshold_by_vertical(calibration)

    classifier = make_model(args)
    classifier.fit(
        train_chats[NULL_FEATURES],
        train_chats["has_price"],
        cat_features=NULL_CATEGORICAL_FEATURES,
    )
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    classifier.save_model(str(args.output_model))
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(
            {
                "thresholds": thresholds,
                "features": NULL_FEATURES,
                "categorical_features": NULL_CATEGORICAL_FEATURES,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not args.fit_only:
        ranker = CatBoostRanker()
        ranker.load_model(str(args.ranker_model))
        answers = hybrid_answers(val_candidates, ranker, classifier, thresholds)
        print_result("Hybrid with separate PRICE/NONE classifier", answers)
    print(f"Saved PRICE/NONE classifier to {args.output_model}")
    print(f"Saved PRICE/NONE configuration to {args.output_config}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a separate PRICE/NONE classifier.")
    parser.add_argument(
        "--train", type=Path, default=ROOT / "encoder_catboost" / "train_oof_candidates.csv"
    )
    parser.add_argument(
        "--val", type=Path, default=ROOT / "encoder_catboost" / "val_candidates_clean.csv"
    )
    parser.add_argument(
        "--ranker-model",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-ranker.cbm",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-none-classifier.cbm",
    )
    parser.add_argument(
        "--output-config",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-none-classifier.json",
    )
    parser.add_argument("--calibration-size", type=float, default=0.2)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-only", action="store_true",
                        help="Save the PRICE/NONE classifier without validation or a ranker.")
    args = parser.parse_args()
    if not 0 < args.calibration_size < 1:
        parser.error("--calibration-size must be between 0 and 1")
    main(args)
