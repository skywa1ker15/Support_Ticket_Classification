"""Show why the first dataset was dropped: its labels carry no signal.

Trains on the original tickets and compares the result with always guessing the
most common label. A useful dataset would beat that guess clearly.
"""
import json

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

from model import ROOT, build_model


def main():
    data = pd.read_csv(ROOT / "data" / "original_tickets.csv")
    text = data["Ticket Subject"].fillna("") + " " + data["Ticket Description"].fillna("")
    result = {"rows": len(data)}
    for column in ("Ticket Type", "Ticket Priority"):
        result[column] = {
            "guessing": round(cross_val_score(DummyClassifier(), text, data[column], cv=3).mean(), 4),
            "trained_model": round(cross_val_score(build_model(), text, data[column], cv=3).mean(), 4),
        }
    (ROOT / "reports" / "original_data_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
