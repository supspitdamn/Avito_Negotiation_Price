import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"(?:\d{{1,3}}(?:[ .\u00a0\u202f]\d{{3}})+|\d+)(?:[.,]\d+)?"
SCALE_WORD = (
    r"тысяч(?:а|и|у)?|тыщ(?:а|и|у)?|миллион(?:а|ов)?|лям(?:а|ов)?"
)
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
    rf"(?:(?P<scale>{SPACE}*{SCALE})(?!\w)\.?)?"
    rf"(?:(?P<currency>{SPACE}*{CURRENCY})(?!\w)\.?)?"
    r"(?!\w)",
    re.IGNORECASE,
)


def predict_price(payload: str) -> str:
    prediction = NONE
    for message in json.loads(payload):
        if message["side"] is not False:
            continue
        text = message["text"]
        for match in PRICE.finditer(text):
            # A final period can end the sentence.
            end = max(match.end(group) for group in ("amount", "scale", "currency"))
            prediction = text[match.start():end]
    return prediction


def evaluate(path: Path) -> None:
    by_vertical = {vertical: Counter() for vertical in VERTICALS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            target = row["target"]
            prediction = predict_price(row["payload"])
            counts = by_vertical[row["vertical"]]
            counts["rows"] += 1
            counts["targets"] += target != NONE
            counts["predictions"] += prediction != NONE
            counts["exact"] += target != NONE and prediction == target

    scores = []
    print(f"{'Vertical':<12} {'Rows':>5} {'F1':>7}")
    for vertical, counts in by_vertical.items():
        denominator = counts["targets"] + counts["predictions"]
        f1 = 2 * counts["exact"] / denominator if denominator else 0.0
        scores.append(f1)
        print(f"{vertical:<12} {counts['rows']:5} {f1:7.2%}")
    macro_f1 = sum(scores) / len(scores)
    print(f"Macro F1: {macro_f1:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the last buyer amount on labeled chats.")
    parser.add_argument("csv_path", nargs="?", type=Path, default=Path("data/val.csv"))
    evaluate(parser.parse_args().csv_path)
