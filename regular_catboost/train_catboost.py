import json
from pathlib import Path
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier
import pandas as pd

from prepare_tables import ROOT, buyer_candidates, context_columns


WINDOW = 4
features = ["candidate", "vertical", *context_columns(WINDOW)]


def read_split(split, window):
    source = pd.read_csv(
        ROOT / "data" / f"{split}.csv",
        usecols=["chat_id", "vertical", "payload", "target"],
        dtype=str,
        keep_default_na=False,
    )
    source["dialogue_row"] = source.index + 1
    columns = ["dialogue_row", "chat_id", "vertical", "candidate", *context_columns(window)]
    candidates = pd.DataFrame.from_records(
        (
            (row.dialogue_row, row.chat_id, row.vertical, *candidate)
            for row in source.itertuples(index=False)
            for candidate in buyer_candidates(row.payload, window)
        ),
        columns=columns,
    )
    targets = source.set_index("dialogue_row")["target"]
    candidates["label"] = candidates["candidate"].eq(candidates["dialogue_row"].map(targets)).astype(int)
    return source.drop(columns="payload"), candidates


def best_candidates(model, candidates, chats, key, feature_columns=features):
    candidates = candidates.assign(probability=model.predict_proba(candidates[feature_columns])[:, 1])
    best_indices = candidates.groupby(key)["probability"].idxmax()
    best = candidates.loc[best_indices, [key, "candidate", "probability"]]
    return chats.merge(best, on=key, how="left", validate="one_to_one")


def f1_by_vertical(chats, threshold):
    vertical = chats["vertical"]
    has_target = chats["target"].ne("NONE")
    has_prediction = chats["probability"].ge(threshold).fillna(False)
    exact = has_target & has_prediction & chats["candidate"].eq(chats["target"])
    targets = has_target.groupby(vertical).sum()
    predictions = has_prediction.groupby(vertical).sum()
    correct = exact.groupby(vertical).sum()
    return (2 * correct / (targets + predictions)).fillna(0)


def sample_calibration_ids(train_chats):
    unique_chats = train_chats.drop_duplicates("chat_id").assign(
        has_target=lambda chats: chats["target"].ne("NONE")
    )

    calibration_chats = unique_chats.groupby(["vertical", "has_target"]).sample(frac=0.2, random_state=42)
    return calibration_chats["chat_id"]


def pick_threshold(chats):
    has_target = chats["target"].ne("NONE")
    targets = has_target.groupby(chats["vertical"]).sum()
    scored = chats.loc[chats["probability"].notna()].copy()
    if scored.empty:
        return float("inf")

    scored["exact"] = has_target & scored["candidate"].eq(scored["target"])
    # Descending thresholds add every candidate with the same probability together.
    counts = (
        scored.groupby(["probability", "vertical"])["exact"]
        .agg(["size", "sum"])
        .unstack(fill_value=0)
        .sort_index(ascending=False)
        .cumsum()
    )
    predictions = counts["size"].reindex(columns=targets.index, fill_value=0)
    correct = counts["sum"].reindex(columns=targets.index, fill_value=0)
    macro_f1 = (2 * correct / (targets + predictions)).fillna(0).mean(axis=1)
    return float(macro_f1.idxmax()) if macro_f1.max() > 0 else float("inf")


def save_trained_model(model, threshold, val_f1, val_rows):
    metadata = model.get_metadata()
    metadata["none_threshold"] = str(threshold)
    metadata["context_window"] = str(WINDOW)
    metadata["validation"] = json.dumps({
        "macro_f1": float(val_f1.mean()),
        "f1_by_vertical": val_f1.to_dict(),
        "rows_by_vertical": val_rows.to_dict(),
    })

    model_path = ROOT / "models" / "catboost.cbm"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / model_path.name
        model.save_model(str(temp_path))
        temp_path.replace(model_path)
    return model_path


def main():
    train_chats, train = read_split("train", WINDOW)

    calibration_ids = sample_calibration_ids(train_chats)
    is_calibration = train["chat_id"].isin(calibration_ids)
    fit = train.loc[~is_calibration]

    calibration_model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=8,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )

    calibration_model.fit(fit[features], fit["label"], cat_features=features)

    calibration = best_candidates(
        calibration_model,
        train.loc[is_calibration],
        train_chats.loc[train_chats["chat_id"].isin(calibration_ids)],
        key="dialogue_row",
    )
    threshold = pick_threshold(calibration)

    ctb = CatBoostClassifier(**calibration_model.get_params())
    ctb.fit(train[features], train["label"], cat_features=features)

    val_chats, val = read_split("val", WINDOW)
    chats = best_candidates(ctb, val, val_chats, key="chat_id")
    val_f1 = f1_by_vertical(chats, threshold)
    val_rows = chats["vertical"].value_counts(sort=False)
    model_path = save_trained_model(ctb, threshold, val_f1, val_rows)

    print(f"Threshold for NONE: {threshold}")
    print(f"{'Vertical':<12} {'Rows':>5} {'F1':>7}")
    for name, rows in val_rows.items():
        print(f"{name:<12} {rows:5} {val_f1[name]:7.2%}")
    print(f"Macro F1: {val_f1.mean():.2%}")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()

