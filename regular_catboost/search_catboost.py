import argparse
from pathlib import Path

from catboost import CatBoostClassifier
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from plot_search import plot_results
from prepare_tables import ROOT, context_columns
from train_catboost import best_candidates, f1_by_vertical, pick_threshold, read_split, sample_calibration_ids


PARAMETERS = {
    "iterations": [200, 300, 400],
    "depth": [4, 6, 8],
    "learning_rate": [0.04, 0.08, 0.12],
    "l2_leaf_reg": [3, 8, 15],
}


def make_folds(chats, candidates, n_splits):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    strata = chats["vertical"] + ":" + chats["target"].ne("NONE").astype(str)
    folds = []
    fold_chats = []
    fold_for_candidate = pd.Series(index=candidates.index, dtype=int)
    for _, indices in splitter.split(chats, strata, groups=chats["chat_id"]):
        held_out = chats.iloc[indices]
        in_fold = candidates["dialogue_row"].isin(held_out["dialogue_row"])
        fit_indices = candidates.index[~in_fold].to_numpy()
        score_indices = candidates.index[in_fold].to_numpy()
        fold_for_candidate.loc[in_fold] = len(folds)
        folds.append((fit_indices, score_indices))
        fold_chats.append(held_out)
    return folds, fold_chats, fold_for_candidate


def main(args):
    train_chats, train = read_split("train", max(args.windows))
    calibration_ids = sample_calibration_ids(train_chats)
    in_calibration = train["chat_id"].isin(calibration_ids)
    calibration = train.loc[in_calibration]
    search = train.loc[~in_calibration].reset_index(drop=True)
    calibration_chats = train_chats.loc[train_chats["chat_id"].isin(calibration_ids)]
    search_chats = train_chats.loc[~train_chats["chat_id"].isin(calibration_ids)]
    folds, fold_chats, fold_for_candidate = make_folds(search_chats, search, args.folds)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def score_fold(model, X, _):
        columns = list(X.columns)
        calibration_predictions = best_candidates(
            model, calibration, calibration_chats, key="dialogue_row", feature_columns=columns
        )
        threshold = pick_threshold(calibration_predictions)
        fold = int(fold_for_candidate.loc[X.index[0]])
        predictions = best_candidates(
            model, search.loc[X.index], fold_chats[fold], key="dialogue_row", feature_columns=columns
        )
        return f1_by_vertical(predictions, threshold).mean()

    results = []
    for window in args.windows:
        columns = ["candidate", "vertical", *context_columns(window)]
        model = CatBoostClassifier(
            random_seed=42,
            thread_count=args.threads,
            allow_writing_files=False,
            verbose=False,
        )
        tuning = RandomizedSearchCV(
            model,
            PARAMETERS,
            n_iter=args.n_iter,
            cv=folds,
            scoring=score_fold,
            refit=False,
            random_state=42,
            error_score="raise",
        )
        tuning.fit(search[columns], search["label"], cat_features=columns)
        scores = tuning.cv_results_
        for i, params in enumerate(scores["params"]):
            results.append({
                "window": window,
                **params,
                "mean_macro_f1": scores["mean_test_score"][i],
                "std_macro_f1": scores["std_test_score"][i],
                **{f"fold_{k + 1}": scores[f"split{k}_test_score"][i] for k in range(args.folds)},
            })
        print(f"Window {window}: best CV macro-F1 {tuning.best_score_:.2%}", flush=True)

    results = pd.DataFrame(results).sort_values("mean_macro_f1", ascending=False, kind="stable")
    results_path = args.output_dir / "cv_results.csv"
    results.to_csv(results_path, index=False)
    plot_results(results_path, args.output_dir / "macro_f1.png")

    winner = results.iloc[0]
    window = int(winner["window"])
    columns = ["candidate", "vertical", *context_columns(window)]
    params = {name: type(values[0])(winner[name]) for name, values in PARAMETERS.items()}
    model = CatBoostClassifier(
        **params, cat_features=columns, random_seed=42, thread_count=args.threads,
        allow_writing_files=False, verbose=False,
    )
    model.fit(search[columns], search["label"])
    calibration_predictions = best_candidates(
        model, calibration, calibration_chats, key="dialogue_row", feature_columns=columns
    )
    threshold = pick_threshold(calibration_predictions)
    model = CatBoostClassifier(**model.get_params())
    model.fit(train[columns], train["label"])
    val_chats, val = read_split("val", window)
    predictions = best_candidates(model, val, val_chats, key="chat_id", feature_columns=columns)
    f1 = f1_by_vertical(predictions, threshold)

    print(f"Best window: {window}")
    print(f"Best parameters: {params}")
    print(f"CV macro-F1: {winner['mean_macro_f1']:.2%}")
    print(f"Threshold for NONE: {threshold}")
    print(f"{'Vertical':<12} {'Rows':>5} {'F1':>7}")
    for name, rows in val_chats["vertical"].value_counts(sort=False).items():
        print(f"{name:<12} {rows:5} {f1[name]:7.2%}")
    print(f"Val macro-F1: {f1.mean():.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search CatBoost parameters and context windows.")
    parser.add_argument("--windows", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--n-iter", type=int, default=4, help="Random configurations per window.")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "regular_catboost" / "search_results")
    args = parser.parse_args()
    if min(args.windows) < 0:
        parser.error("--windows must be non-negative")
    main(args)
