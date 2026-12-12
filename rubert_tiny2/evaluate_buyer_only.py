import argparse
import json
from pathlib import Path

from prepare_data import ROOT, read_source_chats
from train_rubert import VERTICALS, evaluate, latest_saved_run, load_saved_run, macro_f1, predict_chats, resolve_device


def main(args):
    device = resolve_device(args.device)
    run = args.run_dir
    model, tokenizer, settings = load_saved_run(run, device)
    threshold = float(settings.none_threshold)
    val = list(read_source_chats(args.val_csv))

    print(f"Model: {run}", flush=True)
    print(f"Device: {device}. Evaluating {len(val)} chats with threshold {threshold}.", flush=True)
    unrestricted = predict_chats(model, val, tokenizer, settings, device)
    buyer_only = predict_chats(model, val, tokenizer, settings, device, buyer_only=True)
    baseline = evaluate(val, unrestricted, threshold)
    adjusted = evaluate(val, buyer_only, threshold)

    print(f"{'Vertical':<12} {'All spans':>10} {'Buyer only':>10}")
    for vertical in VERTICALS:
        print(f"{vertical:<12} {baseline[vertical]:10.2%} {adjusted[vertical]:10.2%}")
    print(f"{'Macro F1':<12} {macro_f1(baseline):10.2%} {macro_f1(adjusted):10.2%}")

    report = {
        "none_threshold": settings.none_threshold,
        "val_f1_all_spans": baseline,
        "val_f1_buyer_only": adjusted,
        "val_macro_f1_all_spans": macro_f1(baseline),
        "val_macro_f1_buyer_only": macro_f1(adjusted),
    }
    report_path = run / "buyer_only.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare RuBERT answer spans with and without a buyer-only constraint.")
    parser.add_argument("--run-dir", type=Path, help="Saved model directory. Defaults to the latest run.")
    parser.add_argument("--val-csv", type=Path, default=ROOT / "data" / "val.csv")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = latest_saved_run()
        if args.run_dir is None:
            parser.error("No saved RuBERT runs found. Pass --run-dir.")
    main(args)
