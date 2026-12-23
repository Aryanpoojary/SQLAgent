"""Compare first and final results from the same trajectory."""
import argparse
import os
from contextlib import closing

from dotenv import load_dotenv
from openai import OpenAIError

from agent import DEFAULT_MODEL, make_client, solve
from db_utils import SAMPLE, load_csv, prepare


def cases(df):
    return [
        ("How many orders are there?", [(len(df),)]),
        ("What is the sum of total_sales?", [(df.total_sales.sum(),)]),
        ("List region and sum of total_sales by region.",
         list(df.groupby("region").total_sales.sum().items())),
        ("List category and total units sold per category.",
         list(df.groupby("category").units_sold.sum().items())),
        ("How many orders sold at least 8 units?", [((df.units_sold >= 8).sum(),)]),
        ("Return product and total sales for the highest revenue product.",
         list(df.groupby("product").total_sales.sum().nlargest(1).items())),
    ]


def normalize(rows):
    return sorted(tuple(v if isinstance(v, str) else round(float(v), 2)
                        for v in row) for row in rows)


def matches(result, expected):
    if result is None:
        return False
    try:
        return normalize(result.itertuples(index=False, name=None)) == normalize(expected)
    except (TypeError, ValueError, OverflowError):
        return False


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    key = os.getenv("NVIDIA_API_KEY")
    if not key:
        parser.error("Set NVIDIA_API_KEY in .env first.")
    client = make_client(key)
    frame = load_csv(SAMPLE)
    db, schema = prepare(frame)
    tests = cases(frame)
    first = final = 0
    with closing(db):
        for question, expected in tests:
            try:
                attempts = solve(client, args.model, db, schema, question)
            except OpenAIError as exc:
                raise SystemExit(f"Benchmark incomplete: {type(exc).__name__}. Check key and model.") from None
            a = matches(attempts[0].result, expected)
            b = matches(attempts[-1].result, expected)
            first += a
            final += b
            print(f"{question}  first={a} final={b} attempts={len(attempts)}")
    for label, score in [("One-shot", first), ("Self-corrected", final)]:
        print(f"{label}: {score}/{len(tests)} ({score/len(tests):.1%})")


if __name__ == "__main__":
    main()
