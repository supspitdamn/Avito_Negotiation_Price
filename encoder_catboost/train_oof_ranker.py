import argparse
from pathlib import Path

from catboost import CatBoostRanker

from train_ranker import (
    CONTEXT_FEATURES,
    grouped_pool,
    groups_with_gold,
)
from train_reranker import NONE, ROOT, best_rows, print_comparison, read_candidates


def main(args):
    oof = read_candidates(args.train)
    val = read_candidates(args.val)
    features = CONTEXT_FEATURES
    feature_name = "context"
    missing = [feature for feature in features if feature not in oof or feature not in val]
    if missing:
        raise ValueError(f"Selected features are missing from train or val: {missing}")

    train = groups_with_gold(oof)
    val_positive = val.loc[val["target"].ne(NONE)].copy()
    train_positive_chats = oof.loc[
        oof["target"].ne(NONE), "candidate_group_id"
    ].nunique()
    omitted = train_positive_chats - train["candidate_group_id"].nunique()
    print(
        f"OOF ranker train: {train['candidate_group_id'].nunique()} groups / {len(train)} rows; "
        f"omitted {omitted} positive chats without gold in top-K."
    )
    print(
        f"Validation: {val_positive['candidate_group_id'].nunique()} positive chats / "
        f"{len(val_positive)} candidate rows."
    )

    print(f"Feature set: {feature_name} ({len(features)}).")
    train_pool, _ = grouped_pool(train, features)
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

    val_positive["ranker_score"] = model.predict(val_positive[features])
    encoder_best = val_positive.loc[val_positive["rank"].eq(1)].copy()
    reranked = best_rows(val_positive, "ranker_score")
    print("\nFull validation ranking result:")
    print_comparison(val_positive, encoder_best, reranked)

    importance = sorted(
        zip(
            features,
            model.get_feature_importance(data=train_pool),
            strict=True,
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    print("\nTop feature importances:")
    for feature, value in importance[:15]:
        print(f"  {feature:<32} {value:8.3f}")

    output_model = args.output_model
    if output_model is None:
        filename = "encoder-catboost-ranker.cbm"
        output_model = ROOT / "models" / filename
    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output_model))
    print(f"Saved OOF-trained ranker to {output_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train on OOF candidates and rank full val.")
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "encoder_catboost" / "train_oof_candidates.csv",
    )
    parser.add_argument(
        "--val", type=Path, default=ROOT / "encoder_catboost" / "val_candidates.csv"
    )
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-function", choices=("YetiRank", "PairLogit"), default="YetiRank")
    parser.add_argument("--output-model", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.depth, args.thread_count) < 1:
        parser.error("Iterations, depth, and thread count must be positive")
    main(args)
