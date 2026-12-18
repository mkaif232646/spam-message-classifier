"""Naive Bayes spam classifier implemented from scratch.

Idea in one paragraph: during training we count how often each word
appears in spam messages and in normal ("ham") messages.  To classify a
new message we ask, for each class, "how likely is this class overall,
and how likely are these words if the message belonged to that class?"
Bayes' theorem combines those numbers, and the class with the higher
score wins.  It is called *naive* because it treats every word as if it
were independent of the others -- not strictly true, but it works
surprisingly well for spam filtering and is easy to explain.

Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("spam", "ham")
_WORD_PATTERN = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Split a message into lowercase word tokens.

    Punctuation is dropped, so ``"Win cash NOW!"`` becomes
    ``["win", "cash", "now"]``.
    """
    return _WORD_PATTERN.findall(text.lower())


def load_dataset(csv_path: str | Path) -> tuple[list[str], list[str]]:
    """Load messages and labels from a CSV with ``label,message`` columns."""
    messages: list[str] = []
    labels: list[str] = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"label", "message"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("CSV must contain 'label' and 'message' columns.")
        for row in reader:
            label = row["label"].strip().lower()
            if label not in LABELS:
                raise ValueError(f"Unknown label: {label!r} (expected spam or ham)")
            messages.append(row["message"])
            labels.append(label)
    if not messages:
        raise ValueError("Dataset is empty.")
    return messages, labels


def train_test_split(
    messages: list[str],
    labels: list[str],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Reproducibly shuffle and split messages into train/test sets."""
    if len(messages) != len(labels):
        raise ValueError("messages and labels must have the same length.")
    indices = list(range(len(messages)))
    random.Random(seed).shuffle(indices)
    test_size = max(1, round(len(indices) * test_ratio))
    test_idx, train_idx = indices[:test_size], indices[test_size:]
    return (
        [messages[i] for i in train_idx],
        [messages[i] for i in test_idx],
        [labels[i] for i in train_idx],
        [labels[i] for i in test_idx],
    )


class NaiveBayesClassifier:
    """Multinomial Naive Bayes for two classes: ``spam`` and ``ham``.

    ``alpha`` is the Laplace smoothing value.  Without smoothing, a word
    that never appeared in spam during training would give spam a
    probability of exactly zero, wiping out all other evidence.  Adding
    ``alpha`` to every word count avoids that.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocabulary: set[str] = set()
        self._fitted = False

    def fit(self, messages: list[str], labels: list[str]) -> "NaiveBayesClassifier":
        """Count class frequencies and per-class word frequencies."""
        if len(messages) != len(labels) or not messages:
            raise ValueError("messages and labels must be non-empty and equal length.")
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.vocabulary = set()

        for message, label in zip(messages, labels):
            if label not in LABELS:
                raise ValueError(f"Unknown label: {label!r}")
            self.class_counts[label] += 1
            for token in tokenize(message):
                self.word_counts[label][token] += 1
                self.vocabulary.add(token)

        missing = [label for label in LABELS if self.class_counts[label] == 0]
        if missing:
            raise ValueError(f"Training data has no examples for: {missing}")
        self._fitted = True
        return self

    def _log_score(self, tokens: list[str], label: str) -> float:
        """Log of P(label) * product of P(word | label) for each word.

        Working with logarithms turns multiplication into addition, which
        avoids tiny probabilities underflowing to zero.
        """
        total_messages = sum(self.class_counts.values())
        score = math.log(self.class_counts[label] / total_messages)

        total_words = sum(self.word_counts[label].values())
        denominator = total_words + self.alpha * len(self.vocabulary)
        for token in tokens:
            count = self.word_counts[label].get(token, 0)
            score += math.log((count + self.alpha) / denominator)
        return score

    def predict(self, message: str) -> str:
        """Return the most likely label (``"spam"`` or ``"ham"``)."""
        probabilities = self.predict_proba(message)
        return max(probabilities, key=probabilities.get)

    def predict_proba(self, message: str) -> dict[str, float]:
        """Return a probability for each label; the values sum to 1.

        These come from normalising the two log-scores (the softmax
        trick).  Treat them as a confidence hint, not exact odds --
        Naive Bayes tends to be over-confident.
        """
        if not self._fitted:
            raise RuntimeError("Classifier has not been fitted yet.")
        tokens = tokenize(message)
        log_scores = {label: self._log_score(tokens, label) for label in LABELS}
        # Subtract the max before exp() for numerical stability.
        peak = max(log_scores.values())
        weights = {label: math.exp(score - peak) for label, score in log_scores.items()}
        total = sum(weights.values())
        return {label: weight / total for label, weight in weights.items()}


def accuracy(actual: list[str], predicted: list[str]) -> float:
    """Fraction of predictions that are correct (0.0 to 1.0)."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must be non-empty and equal length.")
    correct = sum(1 for a, p in zip(actual, predicted) if a == p)
    return correct / len(actual)
