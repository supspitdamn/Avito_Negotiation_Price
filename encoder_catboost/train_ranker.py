import argparse
from pathlib import Path

from catboost import CatBoostRanker, Pool

from train_reranker import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NONE,
    ROOT,
    best_rows,
    print_comparison,
    read_candidates,
    split_chat_ids,
)


CONTEXT_FEATURES = [
    *CATEGORICAL_FEATURES,
    "buyer_message_index",
    "buyer_message_count",
    "is_last_buyer_message",
]


def groups_with_gold(candidates):
    positive = candidates.loc[candidates["target"].ne(NONE)].copy()
    has_gold = positive.groupby("candidate_group_id")["label"].transform("max").eq(1)
    return positive.loc[has_gold].sort_values(["candidate_group_id", "rank"])


def grouped_pool(candidates, features):
    ordered = candidates.sort_values(["candidate_group_id", "rank"])
    return Pool(
        data=ordered[features],
        label=ordered["label"],
        cat_features=[feature for feature in CATEGORICAL_FEATURES if feature in features],
        group_id=ordered["candidate_group_id"],
        feature_names=features,
    ), ordered


def main(args):
    candidates = read_candidates(args.input)
    features = FEATURES if args.feature_set == "all" else CONTEXT_FEATURES
    train_ids, test_ids = split_chat_ids(candidates, args.test_size, args.seed)

    train_all = candidates.loc[candidates["chat_id"].isin(train_ids)].copy()
    train = groups_with_gold(train_all)
    test = candidates.loc[
        candidates["chat_id"].isin(test_ids) & candidates["target"].ne(NONE)
    ].copy()
    train_gold_chats = train["candidate_group_id"].nunique()
    omitted_train_chats = (
        train_all.loc[train_all["target"].ne(NONE), "candidate_group_id"].nunique()
        - train_gold_chats
    )
    print(
        f"Ranker data: {train_gold_chats} train groups with gold / "
        f"{test['candidate_group_id'].nunique()} positive test groups. "
        f"Omitted {omitted_train_chats} train groups without gold in top-K."
    )
    if train.empty or test.empty:
        raise ValueError("The train or test ranking split is empty.")

    print(f"Feature set: {args.feature_set} ({len(features)} features).")
    train_pool, train = grouped_pool(train, features)
    model = CatBoostRanker(
        loss_function=args.loss_function,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=8,
        random_seed=args.seed,
        thread_count=args.thread_count,
        allow_writing_files=False,
        verbose=100,
    )
    model.fit(train_pool)

    test["ranker_score"] = model.predict(test[features])
    encoder_best = test.loc[test["rank"].eq(1)].copy()
    reranked = best_rows(test, "ranker_score")
    print_comparison(test, encoder_best, reranked)

    if args.output_model is not None:
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(args.output_model))
        print(f"Saved diagnostic ranker to {args.output_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a groupwise CatBoost span ranker.")
    parser.add_argument(
        "--input", type=Path, default=ROOT / "encoder_catboost" / "val_candidates.csv"
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-function", choices=("YetiRank", "PairLogit"), default="YetiRank")
    parser.add_argument("--feature-set", choices=("all", "context"), default="all")
    parser.add_argument("--output-model", type=Path)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    if min(args.iterations, args.depth, args.thread_count) < 1:
        parser.error("Iterations, depth, and thread count must be positive")
    main(args)
