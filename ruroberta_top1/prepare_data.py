import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def prepare_chat(row, dialogue_row):
    lines = [f"Категория: {row['vertical']}"]
    buyer_spans = []
    offset = len(lines[0]) + 1
    target = row.get("target")
    buyer_start = seller_start = None

    for message in json.loads(row["payload"]):
        seller = message["side"]
        prefix = "Продавец: " if seller else "Покупатель: "
        text = message["text"]
        text_start = offset + len(prefix)
        if not seller and text:
            buyer_spans.append((text_start, text_start + len(text)))
        if target and target != "NONE":
            # Keep the last exact occurrence for each role.
            index = text.rfind(target)
            if index != -1:
                start = text_start + index
                if seller:
                    seller_start = start
                else:
                    buyer_start = start
        lines.append(prefix + text)
        offset += len(lines[-1]) + 1

    chat = {
        "dialogue_row": dialogue_row,
        "chat_id": row["chat_id"],
        "vertical": row["vertical"],
        "context": "\n".join(lines),
        "buyer_spans": buyer_spans,
    }
    if "target" in row:
        start = buyer_start if buyer_start is not None else seller_start
        chat.update(
            target=target,
            answer_start=start,
            answer_end=start + len(target) if start is not None else None,
        )
    return chat


def read_source_chats(source_path):
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        for dialogue_row, row in enumerate(csv.DictReader(source), start=1):
            yield prepare_chat(row, dialogue_row)


def prepare_split(source_path, output_path):
    counts = Counter()
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for chat in read_source_chats(source_path):
            output.write(json.dumps(chat, ensure_ascii=False) + "\n")
            counts["rows"] += 1
            if "target" in chat:
                if chat["target"] == "NONE":
                    counts["none"] += 1
                elif chat["answer_start"] is None:
                    counts["unmatched"] += 1
                else:
                    counts["span"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Prepare full dialogues and character spans for ruRoBERTa.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ruroberta_top1" / "data")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as cleanup:
        counts = {}
        staged = {}
        for split in SPLITS:
            # Sibling temporary files inherit the destination folder's Windows permissions.
            with NamedTemporaryFile(dir=args.output_dir, prefix=f".{split}-", delete=False) as temporary:
                temp_path = Path(temporary.name)
            cleanup.callback(temp_path.unlink, missing_ok=True)
            staged[split] = temp_path
            counts[split] = prepare_split(args.data_dir / f"{split}.csv", temp_path)

        for split in SPLITS:
            path = args.output_dir / f"{split}.jsonl"
            staged[split].replace(path)
            stats = counts[split]
            summary = f"{split}: {stats['rows']} chats"
            if split != "test":
                summary += f", {stats['span']} spans, {stats['none']} NONE, {stats['unmatched']} unmatched"
            print(summary)


if __name__ == "__main__":
    main()
