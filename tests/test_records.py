import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tritkit.data.records import (
    document_id,
    find_files,
    in_train_split,
    load_records,
    normalise,
    split_for,
)
from tritkit.errors import DataError


def test_normalise_removes_zero_width_and_unifies_lines():
    text = "  a\u200bb \r\n  c\rd  "
    assert normalise(text) == "ab\nc\nd"


def test_normalise_is_nfc_not_nfkc():
    # NFC composes e + acute into é; NFKC would also turn the ligature ﬁ into
    # "fi", which NFC must leave alone.
    assert normalise("e\u0301") == "é"
    assert normalise("ﬁ") == "ﬁ"


def test_document_id_is_short_stable_and_content_based():
    first = document_id("question", "answer")
    assert first == document_id("question", "answer")
    assert len(first) == 16
    assert first != document_id("question", "other answer")
    assert first != document_id("questionanswer")


def test_split_is_derived_from_the_id_and_stable():
    ident = document_id("some record")
    expected = "train" if in_train_split(ident) else "val"
    assert split_for({}, ident) == expected
    assert split_for({"split": "val"}, ident) == "val"
    assert split_for({"split": " TRAIN "}, ident) == "train"
    assert split_for({"split": "other"}, ident) == expected


def test_find_files_rejects_missing_directories_and_bad_suffixes(tmp_path):
    with pytest.raises(DataError):
        find_files(tmp_path / "absent")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataError):
        find_files(empty)

    bad = tmp_path / "rows.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DataError):
        find_files(bad)


def test_load_jsonl_skips_blanks_and_handles_a_bom(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\ufeff" + json.dumps({"text": "one"}) + "\n\n" +
        json.dumps({"text": "two"}) + "\n",
        encoding="utf-8",
    )
    assert load_records(path) == [{"text": "one"}, {"text": "two"}]


def test_load_jsonl_reports_the_bad_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text": "ok"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DataError) as caught:
        load_records(path)
    assert "rows.jsonl:2" in str(caught.value)


def test_load_jsonl_requires_objects(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DataError):
        load_records(path)


def test_empty_input_raises(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataError):
        load_records(path)


def test_load_parquet_rows(tmp_path):
    path = tmp_path / "rows.parquet"
    table = pa.table({
        "question": ["q1", "q2"],
        "answer": ["a1", "a2"],
        "split": ["train", "val"],
    })
    pq.write_table(table, path)
    assert load_records(path) == [
        {"question": "q1", "answer": "a1", "split": "train"},
        {"question": "q2", "answer": "a2", "split": "val"},
    ]


def test_directory_loads_every_supported_file(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        json.dumps({"text": "a"}) + "\n", encoding="utf-8"
    )
    pq.write_table(pa.table({"text": ["b"]}), tmp_path / "b.parquet")
    assert load_records(tmp_path) == [{"text": "a"}, {"text": "b"}]
