"""Command-line interface for the Naive Bayes spam classifier.

Examples
--------
Check accuracy on a held-out test split::

    python3 main.py evaluate

Classify one message::

    python3 main.py classify "Congratulations! You won a free prize, claim now"

Or run it with no arguments and type messages interactively::

    python3 main.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spam_classifier import (
    NaiveBayesClassifier,
    accuracy,
    load_dataset,
    train_test_split,
)

DEFAULT_DATA = Path(__file__).parent / "data" / "messages.csv"


def train_on_all_data(data_path: str) -> NaiveBayesClassifier:
    messages, labels = load_dataset(data_path)
    return NaiveBayesClassifier().fit(messages, labels)


def show_prediction(classifier: NaiveBayesClassifier, message: str) -> None:
    probabilities = classifier.predict_proba(message)
    label = max(probabilities, key=probabilities.get)
    print(f"Message : {message}")
    print(f"Prediction: {label.upper()} "
          f"(spam {probabilities['spam']:.1%}, ham {probabilities['ham']:.1%})")


def command_evaluate(args: argparse.Namespace) -> None:
    """Train on part of the data and report accuracy on the rest."""
    messages, labels = load_dataset(args.data)
    x_train, x_test, y_train, y_test = train_test_split(messages, labels)

    classifier = NaiveBayesClassifier().fit(x_train, y_train)
    train_pred = [classifier.predict(m) for m in x_train]
    test_pred = [classifier.predict(m) for m in x_test]

    print(f"Dataset: {len(messages)} messages "
          f"({labels.count('spam')} spam / {labels.count('ham')} ham)")
    print(f"Split  : {len(x_train)} train / {len(x_test)} test")
    print(f"Vocabulary size: {len(classifier.vocabulary)} words")
    print(f"\nTrain accuracy: {accuracy(y_train, train_pred):.1%}")
    print(f"Test  accuracy: {accuracy(y_test, test_pred):.1%}")

    print("\nTest predictions")
    for message, actual, predicted in zip(x_test, y_test, test_pred):
        mark = "OK  " if actual == predicted else "MISS"
        print(f"  [{mark}] actual={actual:<4} predicted={predicted:<4}  {message}")


def command_classify(args: argparse.Namespace) -> None:
    classifier = train_on_all_data(args.data)
    show_prediction(classifier, args.message)


def interactive(args: argparse.Namespace) -> None:
    classifier = train_on_all_data(args.data)
    print("Spam classifier ready. Type a message and press Enter.")
    print("Type 'quit' to exit.\n")
    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"quit", "exit"}:
            break
        if message:
            show_prediction(classifier, message)
            print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify messages as spam or ham with Naive Bayes from scratch."
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATA),
        help="Path to the CSV dataset (default: data/messages.csv)",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("evaluate", help="Show train/test accuracy")
    classify = subparsers.add_parser("classify", help="Classify a single message")
    classify.add_argument("message", help="The message text, in quotes")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "evaluate":
        command_evaluate(args)
    elif args.command == "classify":
        command_classify(args)
    else:
        interactive(args)


if __name__ == "__main__":
    main()
