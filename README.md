# Spam Message Classifier

A text classifier that labels a message as **spam** or **ham** (normal),
built with the **Naive Bayes** algorithm implemented from scratch using
only the Python standard library. No scikit-learn — the word counting,
smoothing, and probability maths are all written out in plain Python.

> Built as a learning project while studying AIML and machine learning.

## Features

- Multinomial Naive Bayes with **Laplace smoothing**, so words never seen
  in training don't break the prediction
- Log-probabilities to avoid numerical underflow
- Probability estimate for each class (spam vs. ham)
- Reproducible train/test split with accuracy reporting
- Interactive mode: type any message and get an instant prediction
- Unit tests for tokenisation, prediction, and accuracy

## Tech

- Python 3 (standard library only — `csv`, `math`, `re`, `random`,
  `argparse`, `unittest`)
- Sample dataset in `data/messages.csv`: 48 short messages I wrote as
  examples (24 spam / 24 ham). It is intentionally small for learning,
  so treat the accuracy below as a sanity check, not a real-world result.

## How to run

```bash
# Train on part of the data and check accuracy on the held-out test set
python3 main.py evaluate

# Classify a single message
python3 main.py classify "Congratulations! You won a free prize, claim your cash now"

# Interactive mode: keep typing messages, 'quit' to exit
python3 main.py

# Run the tests
python3 -m unittest discover -s tests -v
```

## Example output

```text
$ python3 main.py evaluate
Dataset: 48 messages (24 spam / 24 ham)
Split  : 36 train / 12 test
Vocabulary size: 207 words

Train accuracy: 100.0%
Test  accuracy: 91.7%

Test predictions
  [MISS] actual=ham  predicted=spam  Happy birthday! Hope you have a wonderful day with family
  [OK  ] actual=spam predicted=spam  Win a brand new phone free. Enter the lucky draw today
  [OK  ] actual=ham  predicted=ham   Hi, are we still meeting for lunch tomorrow at one?
  [OK  ] actual=spam predicted=spam  Make money online quickly. This secret trick earns cash daily
  ...
```

```text
$ python3 main.py classify "Congratulations! You won a free prize, claim your cash now"
Message : Congratulations! You won a free prize, claim your cash now
Prediction: SPAM (spam 100.0%, ham 0.0%)

$ python3 main.py classify "Are we meeting for lunch tomorrow after class?"
Message : Are we meeting for lunch tomorrow after class?
Prediction: HAM (spam 0.1%, ham 99.9%)
```

The one test miss ("Happy birthday!...") is a good reminder of the limits
of a tiny dataset: words like "happy" and "wonderful" appear in
promotional spam, and the model has seen too few friendly messages to
know better. Naive Bayes probabilities are also famously over-confident,
so "100.0%" means "very sure", not "certain".

## Project structure

```text
spam-message-classifier/
├── main.py                  # CLI: evaluate / classify / interactive
├── spam_classifier.py       # Naive Bayes implementation
├── data/
│   └── messages.csv         # 48 labelled example messages
└── tests/
    └── test_spam_classifier.py
```

## What I learned

- How Bayes' theorem turns word counts into a classification decision
- Why the "naive" independence assumption still works well for text
- Laplace smoothing and why zero probabilities are dangerous
- Using log-probabilities to keep tiny numbers stable
- Why train/test splitting matters, and how to read a miss honestly
  instead of only reporting the accuracy number

## Future improvements

- Train on a larger, real SMS spam dataset
- Remove stop words ("the", "you", "is") and compare accuracy
- Try bigrams (word pairs like "free prize") as extra features
- Report precision/recall for the spam class, not just accuracy
- Compare with logistic regression implemented from scratch
