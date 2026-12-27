"""Train the ticket classifier and write measured results to reports/metrics.json."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from model import MODEL_PATH, REVIEW_BELOW, ROOT, build_model


def load_data():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    # A few questions appear in both files. Remove them from training so the test stays unseen.
    seen = set(test["text"].str.strip().str.lower())
    overlap = train["text"].str.strip().str.lower().isin(seen)
    return train[~overlap], test, int(overlap.sum())


def routing(model, texts, labels, threshold):
    probabilities = model.predict_proba(texts)
    confident = probabilities.max(axis=1) >= threshold
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return {
        "threshold": threshold,
        "handled_automatically": round(float(confident.mean()), 4),
        "accuracy_when_automatic": round(float((predicted == labels)[confident].mean()), 4),
    }


def add_typos(texts, seed=42):
    """Swap two neighbouring letters inside one longer word of each ticket."""
    random = np.random.default_rng(seed)
    result = []
    for text in texts:
        words = text.split()
        longer = [i for i, word in enumerate(words) if len(word) > 3]
        if longer:
            i = int(random.choice(longer))
            at = int(random.integers(1, len(words[i]) - 2))
            word = words[i]
            words[i] = word[:at] + word[at + 1] + word[at] + word[at + 2:]
        result.append(" ".join(words))
    return result


def main():
    train, test, overlap = load_data()
    fit, validation = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["category"]
    )
    draft = build_model().fit(fit["text"], fit["category"])
    print("Validation, used to choose the review threshold:")
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6):
        print(" ", routing(draft, validation["text"], validation["category"].to_numpy(), threshold))

    model = build_model().fit(train["text"], train["category"])
    predicted = model.predict(test["text"])
    baseline = DummyClassifier().fit(train["text"], train["category"]).predict(test["text"])
    report = classification_report(test["category"], predicted, output_dict=True)
    intents = {name: report[name]["f1-score"] for name in model.classes_}
    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "intents": len(model.classes_),
        "overlapping_rows_removed_from_training": overlap,
        "baseline_accuracy": round(accuracy_score(test["category"], baseline), 4),
        "accuracy": round(accuracy_score(test["category"], predicted), 4),
        "macro_f1": round(f1_score(test["category"], predicted, average="macro"), 4),
        "accuracy_with_one_typo_per_ticket": round(
            accuracy_score(test["category"], model.predict(add_typos(test["text"]))), 4),
        "review_routing": routing(model, test["text"], test["category"].to_numpy(), REVIEW_BELOW),
        "weakest_intents_f1": {k: round(intents[k], 3) for k in sorted(intents, key=intents.get)[:5]},
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
