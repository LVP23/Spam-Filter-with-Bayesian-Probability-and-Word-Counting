import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# Keep emails_dataset.csv in the same folder as this Python file.
DATASET_FILE = Path(__file__).with_name("emails_dataset.csv")
TEST_RATIO = 0.20
RANDOM_SEED = 42


def tokenize(text):
    """Convert text to lowercase word tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def load_dataset(file_path):
    records = []
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = row["label"].strip().lower()
            message = row["text"].strip()
            if label in ("spam", "not_spam") and message:
                records.append((label, message))
    if not records:
        raise ValueError("The dataset is empty or has no valid rows.")
    return records


def split_dataset(records, test_ratio=0.20, seed=42):
    """Split each class separately so both sets contain both labels."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for record in records:
        by_class[record[0]].append(record)

    train, test = [], []
    for items in by_class.values():
        rng.shuffle(items)
        test_count = max(1, round(len(items) * test_ratio))
        test.extend(items[:test_count])
        train.extend(items[test_count:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


class NaiveBayesSpamFilter:
    """Multinomial Naive Bayes classifier implemented without ML libraries."""

    def __init__(self):
        self.class_counts = Counter()
        self.word_counts = {"spam": Counter(), "not_spam": Counter()}
        self.total_words = {"spam": 0, "not_spam": 0}
        self.vocabulary = set()
        self.total_messages = 0

    def fit(self, training_data):
        for label, message in training_data:
            words = tokenize(message)
            self.class_counts[label] += 1
            self.word_counts[label].update(words)
            self.total_words[label] += len(words)
            self.vocabulary.update(words)
            self.total_messages += 1

    def predict_probabilities(self, message):
        vocab_size = len(self.vocabulary)
        scores = {}

        for label in ("spam", "not_spam"):
            # Prior probability with a small smoothing adjustment.
            prior = (self.class_counts[label] + 1) / (
                self.total_messages + 2
            )
            log_score = math.log(prior)

            # Laplace smoothing: add 1 to every word count.
            denominator = self.total_words[label] + vocab_size
            for word in tokenize(message):
                word_probability = (
                    self.word_counts[label][word] + 1
                ) / denominator
                log_score += math.log(word_probability)

            scores[label] = log_score

        # Convert log scores into probabilities safely.
        highest = max(scores.values())
        exp_scores = {label: math.exp(score - highest)
                      for label, score in scores.items()}
        total = sum(exp_scores.values())
        return {label: value / total
                for label, value in exp_scores.items()}

    def predict(self, message):
        probabilities = self.predict_probabilities(message)
        return max(probabilities, key=probabilities.get)


def evaluate(model, test_data):
    labels = ("spam", "not_spam")
    matrix = {actual: {predicted: 0 for predicted in labels}
              for actual in labels}
    correct = 0

    for actual, message in test_data:
        predicted = model.predict(message)
        matrix[actual][predicted] += 1
        if actual == predicted:
            correct += 1

    accuracy = correct / len(test_data) if test_data else 0
    return accuracy, matrix


def main():
    print("=" * 55)
    print("          NAIVE BAYES EMAIL SPAM FILTER")
    print("=" * 55)

    if not DATASET_FILE.exists():
        print(f"Dataset not found: {DATASET_FILE}")
        print("Keep emails_dataset.csv in the same folder as this script.")
        return

    records = load_dataset(DATASET_FILE)
    training_data, testing_data = split_dataset(records, TEST_RATIO, RANDOM_SEED)

    model = NaiveBayesSpamFilter()
    model.fit(training_data)

    accuracy, matrix = evaluate(model, testing_data)

    print(f"\nTotal emails in dataset : {len(records)}")
    print(f"Training emails        : {len(training_data)}")
    print(f"Testing emails         : {len(testing_data)}")
    print(f"Vocabulary size        : {len(model.vocabulary)}")
    print(f"Test accuracy          : {accuracy * 100:.2f}%")

    print("\nConfusion Matrix")
    print("Rows = actual class; columns = predicted class")
    print(f"{'':12} {'Spam':>10} {'Not Spam':>12}")
    print(f"{'Spam':12} {matrix['spam']['spam']:>10} "
          f"{matrix['spam']['not_spam']:>12}")
    print(f"{'Not Spam':12} {matrix['not_spam']['spam']:>10} "
          f"{matrix['not_spam']['not_spam']:>12}")

    print("\nNow test your own email.")
    print("Type 'quit' to stop.\n")

    while True:
        message = input("Enter an email: ").strip()
        if message.lower() in ("quit", "exit"):
            print("Spam filter closed. Goodbye!")
            break
        if not message:
            print("Please enter some email text.\n")
            continue

        probabilities = model.predict_probabilities(message)
        prediction = max(probabilities, key=probabilities.get)

        print(f"Prediction: {'SPAM' if prediction == 'spam' else 'NOT SPAM'}")
        print(f"Spam probability: {probabilities['spam'] * 100:.2f}%")
        print(f"Not spam probability: {probabilities['not_spam'] * 100:.2f}%\n")


if __name__ == "__main__":
    main()
