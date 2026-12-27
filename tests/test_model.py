import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from model import build_model, classify
from train import add_typos, load_data


@pytest.fixture(scope="module")
def trained():
    train, test, _ = load_data()
    return build_model().fit(train["text"], train["category"]), test


def test_no_test_question_is_in_training():
    train, test, _ = load_data()
    clean = lambda column: set(column.str.strip().str.lower())
    assert not clean(train["text"]) & clean(test["text"])


def test_accuracy_does_not_regress(trained):
    model, test = trained
    assert model.score(test["text"], test["category"]) > 0.90


def test_holds_up_with_a_typo_in_every_ticket(trained):
    model, test = trained
    assert model.score(add_typos(test["text"]), test["category"]) > 0.80


def test_nonsense_goes_to_a_person(trained):
    assert classify(trained[0], "zebra trombone gardening")["needs_review"]


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_ticket_is_rejected(trained, text):
    with pytest.raises(ValueError):
        classify(trained[0], text)
