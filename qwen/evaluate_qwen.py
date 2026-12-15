import argparse
from collections import Counter
import csv
from itertools import islice
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
INSTRUCTION = (
    "Найди минимальную цену, которую покупатель называет в ходе торга. "
    "Верни только точный фрагмент из реплики покупателя, сохранив его написание. "
    "Если покупатель не называет цену, ответь NONE. Ответь одной строкой."
)


def read_split(path, limit):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in islice(csv.DictReader(file), limit):
            lines = [f"Категория: {row['vertical']}"]
            for message in json.loads(row["payload"]):
                role = "Продавец" if message["side"] else "Покупатель"
                lines.append(f"{role}: {message['text']}")
            yield {
                "vertical": row["vertical"],
                "target": row["target"],
                "context": "\n".join(lines),
            }


def predict_price(context, args):
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": context},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": args.max_new_tokens},
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)["message"]["content"].strip("\r\n")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama returned HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise SystemExit(f"Local Ollama request failed: {error}. Check that Ollama is running.") from error


def evaluate_split(rows, args):
    targets, predicted, exact = Counter(), Counter(), Counter()
    invalid = 0
    for index, row in enumerate(rows, start=1):
        reply = predict_price(row["context"], args)
        vertical, target = row["vertical"], row["target"]
        targets[vertical] += target != NONE
        predicted[vertical] += reply != NONE
        exact[vertical] += reply != NONE and reply == target
        invalid += not reply or "\n" in reply or "\r" in reply
        if index % 100 == 0 or index == len(rows):
            print(f"Processed {index}/{len(rows)}", flush=True)

    scores = {}
    print(f"{'Vertical':<12} {'Gold':>6} {'Pred.':>6} {'Exact':>6} {'F1':>8}")
    for vertical in VERTICALS:
        denominator = targets[vertical] + predicted[vertical]
        scores[vertical] = 2 * exact[vertical] / denominator if denominator else 0.0
        print(f"{vertical:<12} {targets[vertical]:6d} {predicted[vertical]:6d} "
              f"{exact[vertical]:6d} {scores[vertical]:8.2%}")
    print(f"Macro F1: {sum(scores.values()) / len(scores):.2%}", flush=True)
    print(f"Empty or multiline answers: {invalid}", flush=True)


def main(args):
    for split in args.splits:
        rows = list(read_split(args.data_dir / f"{split}.csv", args.limit))
        if not rows:
            raise ValueError(f"{split} has no labeled rows.")
        print(f"\n{split}: {len(rows)} chats, Ollama model {args.model}", flush=True)
        evaluate_split(rows, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate local Ollama Qwen on Avito dialogues without fine-tuning.")
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("val", "train"))
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--limit", type=int, help="Only score the first N rows of each split for a smoke test.")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Generation length and row limit must be positive.")
    main(args)
