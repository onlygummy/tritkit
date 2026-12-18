import pytest

from tritkit import FieldMapping
from tritkit.errors import ConfigError


def test_default_mapping_is_empty_and_falsy():
    mapping = FieldMapping()
    assert not mapping
    assert mapping.pairs() == ()


def test_mapping_strips_names_and_reports_pairs():
    mapping = FieldMapping(question=" problem ", answer="solution")
    assert mapping
    assert mapping.pairs() == (
        ("question", "problem"),
        ("answer", "solution"),
    )


@pytest.mark.parametrize("kwargs", [
    {"question": ""},
    {"answer": "   "},
    {"text": 3},
])
def test_mapping_rejects_blank_or_non_string_columns(kwargs):
    with pytest.raises(ConfigError):
        FieldMapping(**kwargs)


def test_apply_maps_listed_columns_and_leaves_extras_alone():
    rows = [{"problem": "What is 2+2?", "solution": "It is four, clearly.",
             "extra": "kept"}]
    mapping = FieldMapping(question="problem", answer="solution")

    mapped = mapping.apply(rows)

    assert mapped == [{
        "problem": "What is 2+2?",
        "solution": "It is four, clearly.",
        "extra": "kept",
        "question": "What is 2+2?",
        "answer": "It is four, clearly.",
    }]
    assert "question" not in rows[0]
    assert mapped[0] is not rows[0]


def test_apply_falls_back_to_existing_canonical_columns():
    rows = [{"question": "canonical?", "answer": "canonical answer",
             "problem": "mapped?"}]
    mapped = FieldMapping(question="problem").apply(rows)
    assert mapped[0]["question"] == "mapped?"
    assert mapped[0]["answer"] == "canonical answer"


def test_apply_ignores_missing_source_columns_and_non_dicts():
    rows = [{"question": "keep?", "answer": "kept answer"}, "not a record"]
    mapped = FieldMapping(question="problem").apply(rows)
    assert mapped[0]["question"] == "keep?"
    assert mapped[1] == "not a record"
