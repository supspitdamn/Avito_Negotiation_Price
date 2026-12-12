import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
FIELDS = ("dialogue_row", "chat_id", "vertical", "candidate", "left_2", "left_1", "right_1", "right_2")

# Use the same price formats as the baseline on feat-baseline.
SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"(?:\d{{1,3}}(?:[ .\u00a0\u202f]\d{{3}})+|\d+)(?:[.,]\d+)?"
SCALE_WORD = r"тысяч(?:а|и|у)?|тыщ(?:а|и|у)?|миллион(?:а|ов)?|лям(?:а|ов)?"
NUMBER_WORD = (
    r"один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|\w+надцать|двадцать|тридцать|сорок|\w+десят|девяносто|"
    r"сто|двести|триста|четыреста|\w+сот|полтора"
)
WORD_AMOUNT = (
    rf"(?:(?:{NUMBER_WORD}){SPACE}+){{0,3}}(?:{SCALE_WORD})"
    rf"(?:{SPACE}+(?:{NUMBER_WORD})){{0,2}}"
    r"|сотк[ау]|десятк[ау]|полтинник|полмиллиона|мильон"
)
SCALE = rf"(?:{SCALE_WORD}|млн|мил|тыс|т[рp]|[кkт])"
CURRENCY = r"(?:₽|рубл(?:ей|я|ь)|руб|[рp])"
PRICE = re.compile(
    rf"(?<!\w)(?P<amount>{NUMBER}|{WORD_AMOUNT})"
    rf"(?:(?P<scale>{SPACE}*{SCALE})(?!\w)(?P<scale_dot>\.)?)?"
    rf"(?:(?P<currency>{SPACE}*{CURRENCY})(?!\w)(?P<currency_dot>\.)?)?"
    r"(?!\w)",
    re.IGNORECASE,
)
WORD = re.compile(r"[^\W_]+(?:[-‑][^\W_]+)*")


def context_columns(window: int) -> list[str]:
    return [
        *(f"left_{i}" for i in range(window, 0, -1)),
        *(f"right_{i}" for i in range(1, window + 1)),
    ]


def buyer_candidates(payload: str, window: int = 2):
    for message in json.loads(payload):
        if message["side"] is not False:
            continue
        text = message["text"]
        for match in PRICE.finditer(text):
            # Use the full mention for context, including any currency suffix.
            left = ([""] * window + WORD.findall(text[:match.start()].casefold()))[-window:] if window else []
            right = (WORD.findall(text[match.end():].casefold()) + [""] * window)[:window]

            for group in ("amount", "scale", "scale_dot", "currency", "currency_dot"):
                end = match.end(group)
                if end != -1:
                    yield text[match.start():end], *left, *right


def prepare_split(data_dir: Path, output_dir: Path, split: str) -> None:
    has_target = split != "test"
    filename = f"{split}.csv"
    with (
        (data_dir / filename).open(encoding="utf-8-sig", newline="") as source,
        (output_dir / filename).open("w", encoding="utf-8", newline="") as output,
    ):
        writer = csv.writer(output)
        writer.writerow((*FIELDS, "label") if has_target else FIELDS)
        for row_number, row in enumerate(csv.DictReader(source), start=1):
            for candidate, *context in buyer_candidates(row["payload"]):
                result = [row_number, row["chat_id"], row["vertical"], candidate, *context]
                if has_target:
                    result.append(int(candidate == row["target"]))
                writer.writerow(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare buyer price candidates for CatBoost.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "regular_catboost" / "tables")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.data_dir.resolve() == args.output_dir.resolve():
        parser.error("--output-dir must be different from --data-dir")
    for split in SPLITS:
        prepare_split(args.data_dir, args.output_dir, split)
