import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from prepare_data import ROOT
from train_rubert import (
    NONE,
    VERTICALS,
    evaluate,
    macro_f1,
    pick_threshold,
    predict_chats,
    read_chats,
    split_train,
    train_model,
)


SERVICES = "Services"
MODEL_DIR = ROOT / "models" / "rubert-tiny2"


def main(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    run = args.run_dir
    with (run / "metrics.json").open(encoding="utf-8") as file:
        settings = json.load(file)
    global_threshold = float(settings["none_threshold"])
    train_args = argparse.Namespace(**settings, model=settings["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(run, use_fast=True)
    tokenizer.padding_side = "right"

    train = read_chats(args.data_dir / "train.jsonl")
    fit, calibration = split_train(train, train_args.seed)
    services = [chat for chat in calibration if chat["vertical"] == SERVICES]
    services_with_price = sum(chat["target"] != NONE for chat in services)
    if not services_with_price:
        raise ValueError("The calibration split contains no labeled Services prices.")

    print(f"Model: {run}", flush=True)
    print(f"Device: {device}. Rebuilding the temporary model on {len(fit)} train chats.", flush=True)
    model = train_model(fit, tokenizer, train_args, device)
    calibration_predictions = predict_chats(model, services, tokenizer, train_args, device)
    services_threshold = pick_threshold(services, calibration_predictions, verticals=(SERVICES,))
    print(f"Services threshold: {services_threshold} ({len(services)} calibration chats)", flush=True)
    del model

    val = read_chats(args.data_dir / "val.jsonl")
    model = AutoModelForQuestionAnswering.from_pretrained(run).to(device)
    val_predictions = predict_chats(model, val, tokenizer, train_args, device)
    baseline = evaluate(val, val_predictions, global_threshold)
    adjusted = evaluate(val, val_predictions, global_threshold, thresholds_by_vertical={SERVICES: services_threshold})

    print(f"Global threshold: {global_threshold}")
    print(f"{'Vertical':<12} {'Global':>8} {'Adjusted':>8}")
    for vertical in VERTICALS:
        print(f"{vertical:<12} {baseline[vertical]:8.2%} {adjusted[vertical]:8.2%}")
    print(f"{'Macro F1':<12} {macro_f1(baseline):8.2%} {macro_f1(adjusted):8.2%}")

    report = {
        "global_threshold": settings["none_threshold"],
        "services_threshold": services_threshold if math.isfinite(services_threshold) else "inf",
        "calibration_services_chats": len(services),
        "calibration_services_prices": services_with_price,
        "val_f1_global": baseline,
        "val_f1_adjusted": adjusted,
        "val_macro_f1_global": macro_f1(baseline),
        "val_macro_f1_adjusted": macro_f1(adjusted),
    }
    report_path = run / "services_threshold.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a separate NONE threshold for Services.")
    parser.add_argument("--run-dir", type=Path, help="Saved model directory. Defaults to the latest run.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "rubert_tiny2" / "data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.run_dir is None:
        runs = sorted(path.parent for path in MODEL_DIR.glob("*/metrics.json"))
        if not runs:
            parser.error(f"No saved runs found in {MODEL_DIR}. Pass --run-dir.")
        args.run_dir = runs[-1]
    main(args)
