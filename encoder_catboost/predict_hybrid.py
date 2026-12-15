import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from catboost import CatBoostClassifier, CatBoostRanker


ROOT = Path(__file__).resolve().parents[1]
RUBERT_DIR = ROOT / "rubert_tiny2"
if str(RUBERT_DIR) not in sys.path:
    sys.path.insert(0, str(RUBERT_DIR))

from train_ranker import CONTEXT_FEATURES  # noqa: E402
from train_reranker import NONE, best_rows, read_candidates  # noqa: E402
from train_none_classifier import NULL_FEATURES, chat_table  # noqa: E402


def read_test_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        ids = [row["chat_id"] for row in csv.DictReader(source)]
    if len(ids) != len(set(ids)):
        raise ValueError("Test chat_id values must be unique for hybrid inference.")
    return ids


def write_answers(path, chat_ids, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            writer = csv.writer(output)
            writer.writerow(["chat_id", "target_price"])
            for chat_id in chat_ids:
                writer.writerow([chat_id, predictions.get(chat_id, NONE)])
        temporary.replace(path)


def main(args):
    chat_ids = read_test_ids(args.test)
    candidates = read_candidates(args.candidates)
    unknown = set(candidates["chat_id"]).difference(chat_ids)
    if unknown:
        raise ValueError(f"Candidate file contains {len(unknown)} IDs absent from test.")

    ranker = CatBoostRanker()
    ranker.load_model(str(args.ranker_model))
    none_classifier = CatBoostClassifier()
    none_classifier.load_model(str(args.none_classifier_model))
    with args.none_classifier_config.open(encoding="utf-8") as source:
        thresholds = json.load(source)["thresholds"]

    candidates["ranker_score"] = ranker.predict(candidates[CONTEXT_FEATURES])
    selected = best_rows(candidates, "ranker_score").set_index("candidate_group_id")
    chats = chat_table(candidates).set_index("candidate_group_id")
    chats["price_probability"] = none_classifier.predict_proba(chats[NULL_FEATURES])[:, 1]
    accepted = {
        group_id: row.price_probability >= thresholds[row.vertical]
        for group_id, row in chats.iterrows()
    }
    predictions = {
        row.chat_id: row.candidate if accepted[group_id] else NONE
        for group_id, row in selected.iterrows()
    }
    write_answers(args.output, chat_ids, predictions)
    print(f"Candidate groups: {len(selected)}; missing groups defaulted to NONE: "
          f"{len(chat_ids) - len(selected)}")
    print(f"Predicted prices: {sum(value != NONE for value in predictions.values())}")
    print(f"Saved {len(chat_ids)} answers to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create answer.csv with RuBERT + CatBoost.")
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.csv")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "encoder_catboost" / "test_candidates.csv",
    )
    parser.add_argument(
        "--ranker-model",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-ranker.cbm",
    )
    parser.add_argument(
        "--none-classifier-model",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-none-classifier.cbm",
    )
    parser.add_argument(
        "--none-classifier-config",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-none-classifier.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    main(parser.parse_args())
