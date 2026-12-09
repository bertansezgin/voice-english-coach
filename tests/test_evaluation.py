from pathlib import Path

from coach.evaluation import Item, load_items, score, summarize

ROOT = Path(__file__).resolve().parent.parent


def test_error_item_needs_flag_and_every_phrase():
    it = Item("e03", "I am living in Istanbul since five years.", True,
              ["have been living|'ve been living", "for five years"])
    assert score(it, 'Small fix: "I’ve been living in Istanbul for five years." Nice!')["pass"]
    assert not score(it, 'Small fix: "I have been living in Istanbul since five years."')["pass"]
    assert not score(it, "I've been living in Istanbul for five years, nice.")["pass"]


def test_correct_item_fails_on_false_correction():
    it = Item("c01", "I moved to Ankara three years ago.", False, [])
    assert score(it, "Great! What do you do there?")["pass"]
    assert not score(it, 'Small fix: "I moved to Ankara three years ago."')["pass"]


def test_summary_rates():
    items = {"e": Item("e", "", True, ["x"]), "c": Item("c", "", False, [])}
    s = summarize([{"id": "e", "pass": True, "flagged": True}, {"id": "c", "pass": False, "flagged": True}], items)
    assert s["correction_accuracy"] == 1.0 and s["false_correction_rate"] == 1.0


def test_eval_set_is_well_formed():
    items = load_items(ROOT / "bench/data/eval_set.jsonl")
    assert len(items) == len({i.id for i in items}) == 26
    for i in items:
        assert bool(i.expect) == i.has_error
        # the learner's own sentence must not already pass its expectation
        if i.has_error:
            assert not score(i, "Small fix: " + i.text)["pass"], i.id
