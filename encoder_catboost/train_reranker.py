import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from catboost import CatBoostClassifier
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
CONTEXT_SIZE = 4
INPUT_CATEGORICAL_FEATURES = [
    "vertical",
    "candidate",
    *(f"left_{index}" for index in range(CONTEXT_SIZE, 0, -1)),
    *(f"right_{index}" for index in range(1, CONTEXT_SIZE + 1)),
]
RELATION_CATEGORICAL_FEATURES = [
    "boundary_relation",
    "added_left",
    "added_right",
    "candidate_first_char",
    "candidate_last_char",
]
CATEGORICAL_FEATURES = [*INPUT_CATEGORICAL_FEATURES, *RELATION_CATEGORICAL_FEATURES]
INPUT_NUMERIC_FEATURES = [
    "rank",
    "start_logit",
    "end_logit",
    "span_score",
    "null_score",
    "margin",
    "gap_to_top1",
    "buyer_message_index",
    "buyer_message_count",
    "is_last_buyer_message",
]
RELATION_NUMERIC_FEATURES = [
    "candidate_char_length",
    "candidate_word_count",
    "same_start_as_top1",
    "same_end_as_top1",
    "same_buyer_message_as_top1",
    "contains_top1_span",
    "inside_top1_span",
    "start_delta_from_top1",
    "end_delta_from_top1",
    "boundary_distance_from_top1",
]
NUMERIC_FEATURES = [*INPUT_NUMERIC_FEATURES, *RELATION_NUMERIC_FEATURES]
FEATURES = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]


def add_relative_features(candidates):
    top1 = candidates.loc[candidates["rank"].eq(1)].set_index("candidate_group_id")
    if len(top1) != candidates["candidate_group_id"].nunique():
        raise ValueError("Every candidate group must have exactly one rank-1 candidate.")

    top_start = candidates["candidate_group_id"].map(top1["start_char"])
    top_end = candidates["candidate_group_id"].map(top1["end_char"])
    top_message = candidates["candidate_group_id"].map(top1["buyer_message_index"])
    same_start = candidates["start_char"].eq(top_start)
    same_end = candidates["end_char"].eq(top_end)
    contains = candidates["start_char"].le(top_start) & candidates["end_char"].ge(top_end)
    inside = candidates["start_char"].ge(top_start) & candidates["end_char"].le(top_end)

    candidates["candidate_char_length"] = candidates["candidate"].str.len()
    candidates["candidate_word_count"] = candidates["candidate"].str.split().str.len()
    candidates["same_start_as_top1"] = same_start.astype(int)
    candidates["same_end_as_top1"] = same_end.astype(int)
    candidates["same_buyer_message_as_top1"] = (
        candidates["buyer_message_index"].eq(top_message).astype(int)
    )
    candidates["contains_top1_span"] = (contains & ~(same_start & same_end)).astype(int)
    candidates["inside_top1_span"] = (inside & ~(same_start & same_end)).astype(int)
    candidates["start_delta_from_top1"] = candidates["start_char"] - top_start
    candidates["end_delta_from_top1"] = candidates["end_char"] - top_end
    candidates["boundary_distance_from_top1"] = (
        candidates["start_delta_from_top1"].abs()
        + candidates["end_delta_from_top1"].abs()
    )

    def relation(row):
        if row.start_delta_from_top1 == 0 and row.end_delta_from_top1 == 0:
            return "top1"
        if row.contains_top1_span:
            if row.start_delta_from_top1 < 0 and row.end_delta_from_top1 > 0:
                return "extends_both"
            if row.start_delta_from_top1 < 0:
                return "extends_left"
            return "extends_right"
        if row.inside_top1_span:
            return "inside_top1"
        if not row.same_buyer_message_as_top1:
            return "other_message"
        return "other_span"

    candidates["boundary_relation"] = candidates.apply(relation, axis=1)
    candidates["added_left"] = ""
    candidates["added_right"] = ""
    for index, row in candidates.loc[candidates["contains_top1_span"].eq(1)].iterrows():
        top_text = top1.at[row["candidate_group_id"], "candidate"]
        text = row["candidate"]
        position = text.find(top_text)
        if position != -1:
            candidates.at[index, "added_left"] = text[:position].casefold()
            candidates.at[index, "added_right"] = text[position + len(top_text):].casefold()
    candidates["candidate_first_char"] = candidates["candidate"].str[:1].str.casefold()
    candidates["candidate_last_char"] = candidates["candidate"].str[-1:].str.casefold()
    return candidates


def read_candidates(path):
    candidates = pd.read_csv(
        path,
        engine="python",
        dtype={
            "chat_id": str,
            "vertical": str,
            "target": str,
            "candidate": str,
        },
        keep_default_na=False,
    )
    required = {
        "chat_id",
        "target",
        "label",
        "start_char",
        "end_char",
        *INPUT_CATEGORICAL_FEATURES,
        *INPUT_NUMERIC_FEATURES,
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"Candidate table is missing columns: {sorted(missing)}")
    if candidates.empty:
        raise ValueError("Candidate table is empty.")

    candidates[INPUT_CATEGORICAL_FEATURES] = candidates[INPUT_CATEGORICAL_FEATURES].astype(str)
    for feature in INPUT_NUMERIC_FEATURES:
        candidates[feature] = pd.to_numeric(candidates[feature], errors="raise")
    candidates["label"] = pd.to_numeric(candidates["label"], errors="raise").astype(int)
    # Candidate rows of each source dialogue are contiguous and start at rank 1.
    # chat_id is not unique in the source, so it cannot serve as a ranking group.
    candidates["candidate_group_id"] = candidates["rank"].eq(1).cumsum()
    candidates = add_relative_features(candidates)
    candidates[CATEGORICAL_FEATURES] = candidates[CATEGORICAL_FEATURES].astype(str)
    return candidates


def split_chat_ids(candidates, test_size, seed):
    chats = candidates.drop_duplicates("chat_id")[
        ["chat_id", "vertical", "target"]
    ].copy()
    chats["has_target"] = chats["target"].ne(NONE)
    rng = random.Random(seed)
    train_ids, test_ids = set(), set()

    for _, stratum in chats.groupby(["vertical", "has_target"], sort=True):
        ids = stratum["chat_id"].tolist()
        rng.shuffle(ids)
        if len(ids) == 1:
            test_count = 0
        else:
            test_count = min(len(ids) - 1, max(1, round(test_size * len(ids))))
        test_ids.update(ids[:test_count])
        train_ids.update(ids[test_count:])

    if not train_ids or not test_ids:
        raise ValueError("Could not create non-empty train and test chat splits.")
    return train_ids, test_ids


def best_rows(candidates, score_column):
    best_indices = candidates.groupby("candidate_group_id", sort=False)[score_column].idxmax()
    return candidates.loc[best_indices].copy()


def exact_by_vertical(candidates):
    gold = Counter()
    exact = Counter()
    for row in candidates.itertuples(index=False):
        if row.target == NONE:
            continue
        gold[row.vertical] += 1
        exact[row.vertical] += row.candidate == row.target
    return gold, exact


def print_comparison(test, encoder_best, reranked):
    gold, encoder_exact = exact_by_vertical(encoder_best)
    _, reranker_exact = exact_by_vertical(reranked)
    oracle_exact = Counter()
    for vertical, group in test.loc[test["target"].ne(NONE)].groupby("vertical"):
        oracle_exact[vertical] = group.groupby("candidate_group_id")["label"].max().sum()

    print(
        f"{'Vertical':<12} {'Gold':>5} {'Encoder@1':>10} "
        f"{'CatBoost@1':>11} {'Oracle@K':>9} {'Delta':>8}"
    )
    total_gold = total_encoder = total_reranker = total_oracle = 0
    for vertical in VERTICALS:
        count = gold[vertical]
        encoder_score = encoder_exact[vertical] / count if count else 0.0
        reranker_score = reranker_exact[vertical] / count if count else 0.0
        oracle_score = oracle_exact[vertical] / count if count else 0.0
        print(
            f"{vertical:<12} {count:5d} {encoder_score:10.2%} "
            f"{reranker_score:11.2%} {oracle_score:9.2%} "
            f"{reranker_score - encoder_score:+8.2%}"
        )
        total_gold += count
        total_encoder += encoder_exact[vertical]
        total_reranker += reranker_exact[vertical]
        total_oracle += oracle_exact[vertical]

    print(
        f"{'Micro':<12} {total_gold:5d} "
        f"{total_encoder / total_gold:10.2%} "
        f"{total_reranker / total_gold:11.2%} "
        f"{total_oracle / total_gold:9.2%} "
        f"{(total_reranker - total_encoder) / total_gold:+8.2%}"
    )

    comparison = encoder_best[["candidate_group_id", "chat_id", "candidate", "target"]].merge(
        reranked[["candidate_group_id", "candidate"]],
        on="candidate_group_id",
        suffixes=("_encoder", "_reranker"),
        validate="one_to_one",
    )
    changed = comparison["candidate_encoder"].ne(comparison["candidate_reranker"])
    positive = comparison["target"].ne(NONE)
    encoder_correct = comparison["candidate_encoder"].eq(comparison["target"])
    reranker_correct = comparison["candidate_reranker"].eq(comparison["target"])
    recovered = positive & ~encoder_correct & reranker_correct
    regressed = positive & encoder_correct & ~reranker_correct
    print(
        f"Changed selections: {changed.sum()}/{len(comparison)}; "
        f"recovered gold: {recovered.sum()}; regressed gold: {regressed.sum()}."
    )


def main(args):
    candidates = read_candidates(args.input)
    train_ids, test_ids = split_chat_ids(candidates, args.test_size, args.seed)
    train = candidates.loc[candidates["chat_id"].isin(train_ids)].copy()
    test = candidates.loc[candidates["chat_id"].isin(test_ids)].copy()
    print(
        f"Split by chat_id: {len(train_ids)} train chats / {len(test_ids)} test chats; "
        f"{len(train)} / {len(test)} candidate rows."
    )

    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=8,
        auto_class_weights="Balanced",
        random_seed=args.seed,
        thread_count=args.thread_count,
        allow_writing_files=False,
        verbose=100,
    )
    model.fit(
        train[FEATURES],
        train["label"],
        cat_features=CATEGORICAL_FEATURES,
    )

    test["reranker_probability"] = model.predict_proba(test[FEATURES])[:, 1]
    encoder_best = test.loc[test["rank"].eq(1)].copy()
    reranked = best_rows(test, "reranker_probability")
    print_comparison(test, encoder_best, reranked)

    if args.output_model is not None:
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(args.output_model))
        print(f"Saved diagnostic model to {args.output_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a diagnostic CatBoost span reranker.")
    parser.add_argument(
        "--input", type=Path, default=ROOT / "encoder_catboost" / "val_candidates.csv"
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-model", type=Path)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    if min(args.iterations, args.depth, args.thread_count) < 1:
        parser.error("Iterations, depth, and thread count must be positive")
    main(args)
