"""Tests for the from-scratch Naive Bayes spam classifier.

Run from the project folder with:
    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from spam_classifier import (  # noqa: E402
    NaiveBayesClassifier,
    accuracy,
    load_dataset,
    tokenize,
    train_test_split,
)

DATA = Path(__file__).parent.parent / "data" / "messages.csv"


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_drops_punctuation(self):
        self.assertEqual(tokenize("Win cash NOW!"), ["win", "cash", "now"])

    def test_keeps_numbers(self):
        self.assertEqual(tokenize("You won 1000 dollars"), ["you", "won", "1000", "dollars"])

    def test_empty_message(self):
        self.assertEqual(tokenize(""), [])


class TestClassifier(unittest.TestCase):
    def setUp(self):
        messages, labels = load_dataset(DATA)
        self.classifier = NaiveBayesClassifier().fit(messages, labels)

    def test_obvious_spam(self):
        message = "Congratulations! You won a free cash prize, claim now!"
        self.assertEqual(self.classifier.predict(message), "spam")

    def test_obvious_ham(self):
        message = "Hi, can we meet for lunch tomorrow after the lecture?"
        self.assertEqual(self.classifier.predict(message), "ham")

    def test_probabilities_sum_to_one(self):
        probabilities = self.classifier.predict_proba("free prize for you")
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertGreater(probabilities["spam"], probabilities["ham"])

    def test_unseen_words_do_not_crash(self):
        # Laplace smoothing should handle words never seen in training.
        prediction = self.classifier.predict("xylophone zebra quantum")
        self.assertIn(prediction, {"spam", "ham"})

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict("hello")

    def test_training_with_one_class_raises(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit(["win cash now"], ["spam"])


class TestDatasetAndAccuracy(unittest.TestCase):
    def test_dataset_is_balanced(self):
        messages, labels = load_dataset(DATA)
        self.assertEqual(len(messages), len(labels))
        self.assertEqual(labels.count("spam"), labels.count("ham"))
        self.assertGreaterEqual(len(messages), 40)

    def test_accuracy_helper(self):
        self.assertAlmostEqual(
            accuracy(["spam", "ham", "ham"], ["spam", "spam", "ham"]), 2 / 3
        )

    def test_held_out_accuracy_is_reasonable(self):
        messages, labels = load_dataset(DATA)
        x_train, x_test, y_train, y_test = train_test_split(messages, labels)
        classifier = NaiveBayesClassifier().fit(x_train, y_train)
        predictions = [classifier.predict(m) for m in x_test]
        # Small hand-written dataset, so we only ask for a sensible score,
        # not perfection.
        self.assertGreaterEqual(accuracy(y_test, predictions), 0.75)


if __name__ == "__main__":
    unittest.main()
