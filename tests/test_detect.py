import json

import pytest

from tritkit import FieldMapping
from tritkit import detect as public_detect
from tritkit.data.detect import Detection, detect_records, pair_fields, record_modes
from tritkit.errors import DataError


def qa(**extra):
    return {"question": "What is this?", "answer": "This is an answer.", **extra}


def messages(*items):
    return {"messages": list(items)}


def msg(role, content="some text here", **extra):
    return {"role": role, "content": content, **extra}


def test_text_is_pretraining_only():
    assert record_modes({"text": "a long piece of prose"}) == ("pretraining",)


def test_question_answer_is_instruction():
    assert record_modes(qa()) == ("instruction",)


def test_instruction_input_output_is_instruction():
    record = {"instruction": "Summarise this", "input": "some input",
              "output": "a short summary"}
    assert record_modes(record) == ("instruction",)
    assert pair_fields(record) == ("Summarise this\nsome input",
                                   "a short summary")


def test_thinking_field_also_offers_reasoning():
    record = qa(thinking="First I count, then I answer.")
    assert record_modes(record) == ("instruction", "reasoning")
    record = qa(reasoning="Another trace.")
    assert record_modes(record) == ("instruction", "reasoning")


def test_messages_are_just_messages():
    record = messages(msg("user"), msg("assistant"))
    assert record_modes(record) == ("messages",)


def test_tool_calls_add_tool_calling():
    record = messages(
        msg("user"),
        msg("assistant", content="", tool_calls=[{"id": "1", "name": "clock"}]),
        msg("tool", content="12:00"),
        msg("assistant", content="It is noon."),
    )
    assert record_modes(record) == ("messages", "tool_calling")


def test_role_tool_adds_tool_calling():
    record = messages(msg("user"), msg("tool", content="result"),
                      msg("assistant"))
    assert record_modes(record) == ("messages", "tool_calling")


def test_reasoning_field_in_assistant_adds_reasoning():
    record = messages(
        msg("user"),
        msg("assistant", content="40", reasoning_content="20 + 20 = 40"),
    )
    assert record_modes(record) == ("messages", "reasoning")


def test_think_tags_in_assistant_add_reasoning():
    record = messages(
        msg("user"),
        msg("assistant", content="Thinking\n6 * 7 = 42\n</think>\n42"),
    )
    assert record_modes(record) == ("messages", "reasoning")


def test_think_tags_are_case_insensitive():
    record = messages(msg("user"), msg("assistant", content="I think THINK"))
    assert "reasoning" not in record_modes(record)


def test_unknown_or_invalid_records_have_no_modes():
    assert record_modes({}) == ()
    assert record_modes({"text": "   "}) == ()
    assert record_modes({"uestion": "x", "answer": "y"}) == ()
    assert record_modes(messages(msg("robot"))) == ()
    assert record_modes(messages(msg("user"))) == ()
    assert record_modes({"messages": "not a list"}) == ()
    assert record_modes("not a dict") == ()


def test_detect_counts_each_mode_and_unknown():
    records = [
        {"text": "x" * 60},
        qa(),
        qa(thinking="trace"),
        messages(msg("user"), msg("assistant")),
        {"nothing": "here"},
    ]
    detection = detect_records(records)
    assert detection.total == 5
    assert detection.counts == {
        "pretraining": 1,
        "instruction": 2,
        "messages": 1,
        "reasoning": 1,
        "tool_calling": 0,
    }
    assert detection.unknown == 1
    assert detection.modes == ("pretraining", "instruction", "messages",
                               "reasoning")


def _detection(**counts):
    base = {name: 0 for name in (
        "pretraining", "instruction", "messages", "reasoning", "tool_calling"
    )}
    base.update(counts)
    return Detection(total=sum(base.values()), counts=base, unknown=0)


def test_primary_mode_is_none_without_supported_records():
    assert _detection().primary_mode is None


def test_primary_mode_uses_the_only_mode_with_records():
    assert _detection(instruction=3).primary_mode == "instruction"


@pytest.mark.parametrize("counts, expected", [
    ({"pretraining": 10, "instruction": 4}, "pretraining"),
    ({"pretraining": 10, "instruction": 5}, "instruction"),
    ({"instruction": 100, "tool_calling": 1}, "instruction"),
    ({"pretraining": 52002, "instruction": 51974}, "instruction"),
])
def test_primary_mode_uses_half_count_threshold(counts, expected):
    assert _detection(**counts).primary_mode == expected


@pytest.mark.parametrize("counts, expected", [
    ({"pretraining": 5, "messages": 5}, "messages"),
    ({"messages": 5, "instruction": 5}, "instruction"),
    ({"instruction": 5, "reasoning": 5}, "reasoning"),
    ({"reasoning": 5, "tool_calling": 5}, "tool_calling"),
])
def test_primary_mode_prefers_the_more_specific_comparable_mode(
    counts, expected,
):
    assert _detection(**counts).primary_mode == expected


def test_detection_describe_names_counts_and_unknown():
    detection = Detection(total=3, counts={
        "pretraining": 1, "instruction": 0, "messages": 1,
        "reasoning": 0, "tool_calling": 0,
    }, unknown=1)
    text = detection.describe()
    assert "3 records" in text
    assert "pretraining 1" in text
    assert "messages 1" in text
    assert "unknown 1" in text


def test_detect_reads_a_jsonl_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps({"text": "a" * 60}) + "\n" + json.dumps(qa()) + "\n",
        encoding="utf-8",
    )
    detection = public_detect(path)
    assert detection.total == 2
    assert detection.modes == ("pretraining", "instruction")


def test_detect_defaults_to_data_directory(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rows.jsonl").write_text(
        json.dumps(qa()) + "\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    assert public_detect().counts["instruction"] == 1


def test_detect_missing_path_raises_data_error(tmp_path):
    with pytest.raises(DataError):
        public_detect(tmp_path / "missing.jsonl")


def test_detect_remaps_source_columns_with_field_mapping(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps({"problem": "What is 2+2?",
                    "solution": "Four, because two and two make four."}) + "\n",
        encoding="utf-8",
    )
    mapping = FieldMapping(question="problem", answer="solution")

    detection = public_detect(path, fields=mapping)

    assert detection.total == 1
    assert detection.modes == ("instruction",)
    assert detection.counts["instruction"] == 1
    assert public_detect(path).unknown == 1
