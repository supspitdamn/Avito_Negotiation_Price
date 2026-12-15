import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from catboost import CatBoostRanker


ROOT = Path(__file__).resolve().parents[1]
RUBERT_DIR = ROOT / "rubert_tiny2"
if str(RUBERT_DIR) not in sys.path:
    sys.path.insert(0, str(RUBERT_DIR))

from train_ranker import CONTEXT_FEATURES  # noqa: E402
from train_reranker import NONE, VERTICALS, best_rows, read_candidates  # noqa: E402
from train_rubert import latest_saved_run  # noqa: E402


def load_none_threshold(run_dir):
    run_dir = run_dir or latest_saved_run()
    if run_dir is None:
        raise ValueError("No saved RuBERT run found; pass --run-dir.")
    with (run_dir / "metrics.json").open(encoding="utf-8") as source:
        value = json.load(source)["none_threshold"]
    return float(value), run_dir


def selected_answers(candidates, selected, threshold, use_top1_gate=True):
    top1 = candidates.loc[candidates["rank"].eq(1)].set_index("candidate_group_id")
    selected = selected.set_index("candidate_group_id")
    gate_margin = top1["margin"] if use_top1_gate else selected["margin"]
    result = selected[["chat_id", "vertical", "target", "candidate"]].copy()
    result["prediction"] = selected["candidate"].where(gate_margin.ge(threshold), NONE)
    return result.reset_index()


def scores_by_vertical(answers):
    targets = Counter()
    predictions = Counter()
    exact = Counter()
    for row in answers.itertuples(index=False):
        targets[row.vertical] += row.target != NONE
        predictions[row.vertical] += row.prediction != NONE
        exact[row.vertical] += row.target != NONE and row.prediction == row.target
    scores = {
        vertical: 2 * exact[vertical] / (targets[vertical] + predictions[vertical])
        if targets[vertical] + predictions[vertical]
        else 0.0
        for vertical in VERTICALS
    }
    return targets, predictions, exact, scores


def print_result(name, answers):
    targets, predictions, exact, scores = scores_by_vertical(answers)
    print(f"\n{name}")
    print(f"{'Vertical':<12} {'Gold':>5} {'Pred.':>6} {'Exact':>6} {'F1':>8}")
    for vertical in VERTICALS:
        print(
            f"{vertical:<12} {targets[vertical]:5d} {predictions[vertical]:6d} "
            f"{exact[vertical]:6d} {scores[vertical]:8.2%}"
        )
    macro = sum(scores.values()) / len(scores)
    print(f"Macro F1: {macro:.2%}")
    return scores, macro


def main(args):
    candidates = read_candidates(args.candidates)
    features = CONTEXT_FEATURES
    missing = [feature for feature in features if feature not in candidates]
    if missing:
        raise ValueError(f"Selected features are missing: {missing}")
    threshold, run_dir = load_none_threshold(args.run_dir)
    print(f"RuBERT run: {run_dir}")
    print(f"NONE threshold: {threshold}")

    encoder_best = candidates.loc[candidates["rank"].eq(1)].copy()
    baseline = selected_answers(candidates, encoder_best, threshold)
    baseline_scores, baseline_macro = print_result("Encoder baseline", baseline)

    ranker = CatBoostRanker()
    ranker.load_model(str(args.ranker_model))
    candidates["ranker_score"] = ranker.predict(candidates[features])
    reranked = best_rows(candidates, "ranker_score")

    hybrid = selected_answers(candidates, reranked, threshold, use_top1_gate=True)
    hybrid_scores, hybrid_macro = print_result(
        "Hybrid: ranker span + encoder NONE gate", hybrid
    )
    print("\nHybrid delta vs baseline")
    for vertical in VERTICALS:
        print(f"{vertical:<12} {hybrid_scores[vertical] - baseline_scores[vertical]:+8.2%}")
    print(f"{'Macro':<12} {hybrid_macro - baseline_macro:+8.2%}")

    own_margin = selected_answers(candidates, reranked, threshold, use_top1_gate=False)
    _, own_margin_macro = print_result(
        "Diagnostic: ranker span + selected span margin", own_margin
    )
    print(f"Delta vs baseline: {own_margin_macro - baseline_macro:+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate full hybrid macro-F1 on val.")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "encoder_catboost" / "val_candidates_clean.csv",
    )
    parser.add_argument(
        "--ranker-model",
        type=Path,
        default=ROOT / "models" / "encoder-catboost-ranker.cbm",
    )
    parser.add_argument("--run-dir", type=Path, help="RuBERT run containing metrics.json.")
    main(parser.parse_args())
