import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from prepare_data import ROOT, read_source_chats
from train_rubert import NONE, latest_saved_run, load_saved_run, predict_chats, resolve_device


def write_answers(path, chats, candidates, threshold):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
        ) as file:
            temporary = Path(file.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            writer = csv.writer(file)
            writer.writerow(["chat_id", "target_price"])
            for chat, (text, score) in zip(chats, candidates, strict=True):
                writer.writerow([chat["chat_id"], text if text and score >= threshold else NONE])
        temporary.replace(path)


def main(args):
    output = args.output or args.run_dir / "answer.csv"
    if output.resolve() == args.input.resolve():
        raise ValueError("The answers must be saved to a different file than the input.")
    chats = list(read_source_chats(args.input))
    if len({chat["chat_id"] for chat in chats}) != len(chats):
        raise ValueError("The input contains duplicate chat_id values.")

    device = resolve_device(args.device)
    model, tokenizer, settings = load_saved_run(args.run_dir, device)
    threshold = float(settings.none_threshold)
    print(f"Model: {args.run_dir}. Predicting {len(chats)} chats on {device}.", flush=True)
    candidates = predict_chats(model, chats, tokenizer, settings, device)
    write_answers(output, chats, candidates, threshold)
    print(f"Saved answers: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict prices from buyer messages with a saved RuBERT model.")
    parser.add_argument("--run-dir", type=Path, help="Saved model directory. Defaults to the latest completed run.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "test.csv")
    parser.add_argument("--output", type=Path, help="Defaults to answer.csv next to the saved model.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = latest_saved_run()
        if args.run_dir is None:
            parser.error("No saved model found. Run rubert_tiny2/train_rubert.py first.")
    main(args)
