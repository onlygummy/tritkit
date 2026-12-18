import numpy as np

from tritkit.data.examples import Example, Message
from tritkit.data.tokenizer import ASSISTANT, END, USER, BPETokenizer


def _pair(ident: str, split: str, question: str, answer: str) -> Example:
    return Example(
        id=ident, split=split, kind="pair",
        question=question, answer=answer, chars=len(question) + len(answer),
    )


def _tokens(path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def _mask(path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint8)


def test_pair_stream_is_markers_plus_mask(tmp_path):
    train = _pair("0" * 16, "train",
                  "What is two plus two?", "Two plus two equals four.")
    val = _pair("1" * 16, "val",
                "What is three plus three?", "Three plus three equals six.")
    prepared = prepare_streams_for_test([train, val], "instruction", tmp_path)

    tokenizer = BPETokenizer.load(tmp_path / "tokenizer.json")
    tokens = _tokens(tmp_path / "train.bin")
    mask = _mask(tmp_path / "train_mask.bin")

    question_ids = tokenizer.encode(train.question)
    answer_ids = tokenizer.encode(train.answer)
    expected = np.array(
        [tokenizer.special(USER)] + question_ids
        + [tokenizer.special(ASSISTANT)] + answer_ids
        + [tokenizer.special(END)],
        dtype=np.uint16,
    )
    expected_mask = np.array(
        [0] * (2 + len(question_ids)) + [1] * (len(answer_ids) + 1),
        dtype=np.uint8,
    )

    assert np.array_equal(tokens, expected)
    assert np.array_equal(mask, expected_mask)
    assert len(tokens) == len(mask)
    assert prepared.train_tokens == len(tokens)
    assert prepared.train_loss_tokens == int(mask.sum())
    assert prepared.val_tokens == len(_tokens(tmp_path / "val.bin"))


def test_reasoning_pair_adds_think_tags_to_the_target(tmp_path):
    train = Example(
        id="0" * 16, split="train", kind="pair",
        question="What is 2+2?", answer="The answer is four.",
        thinking="2 + 2 = 4.", chars=50,
    )
    val = _pair("1" * 16, "val",
                "What is 3+3?", "The answer is six.")
    prepare_streams_for_test([train, val], "reasoning", tmp_path)

    tokenizer = BPETokenizer.load(tmp_path / "tokenizer.json")
    tokens = _tokens(tmp_path / "train.bin").tolist()
    target = " Thinking\n2 + 2 = 4.\n response\nThe answer is four."
    expected = (
        [tokenizer.special(USER)] + tokenizer.encode(train.question)
        + [tokenizer.special(ASSISTANT)] + tokenizer.encode(target)
        + [tokenizer.special(END)]
    )
    assert tokens == expected


def test_chat_stream_marks_only_assistant_tokens(tmp_path):
    train = Example(
        id="0" * 16, split="train", kind="chat", chars=60,
        messages=(
            Message("system", "Be brief."),
            Message("user", "What time is it?"),
            Message("assistant", "It is noon right now."),
        ),
    )
    val = _pair("1" * 16, "val",
                "What is three plus three?", "Three plus three equals six.")
    prepare_streams_for_test([train, val], "messages", tmp_path)

    tokenizer = BPETokenizer.load(tmp_path / "tokenizer.json")
    tokens = _tokens(tmp_path / "train.bin").tolist()
    mask = _mask(tmp_path / "train_mask.bin").tolist()

    expected_tokens: list[int] = []
    expected_mask: list[int] = []
    for message in train.messages:
        ids = tokenizer.encode(message.content)
        if message.role == "assistant":
            expected_tokens += [tokenizer.special(ASSISTANT)] + ids + [tokenizer.special(END)]
            expected_mask += [0] + [1] * (len(ids) + 1)
        else:
            expected_tokens += [tokenizer.special(USER)] + ids
            expected_mask += [0] * (1 + len(ids))

    assert tokens == expected_tokens
    assert mask == expected_mask


def test_pretraining_stream_has_no_mask_and_removes_stale_masks(tmp_path):
    stale_train = tmp_path / "train_mask.bin"
    stale_val = tmp_path / "val_mask.bin"
    stale_train.write_bytes(b"stale")
    stale_val.write_bytes(b"stale")
    train_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    val_text = "lambda mu nu xi omicron pi rho sigma tau upsilon"
    examples = [
        Example(id="0" * 16, split="train", kind="text", text=train_text,
                chars=len(train_text)),
        Example(id="1" * 16, split="val", kind="text", text=val_text,
                chars=len(val_text)),
    ]
    prepared = prepare_streams_for_test(examples, "pretraining", tmp_path)

    assert not stale_train.exists()
    assert not stale_val.exists()
    assert prepared.train_loss_tokens is None
    assert prepared.val_loss_tokens is None
    tokenizer = BPETokenizer.load(tmp_path / "tokenizer.json")
    decoded = tokenizer.decode(_tokens(tmp_path / "train.bin").tolist())
    assert decoded == train_text


def test_missing_train_or_val_split_is_an_error(tmp_path):
    only_train = [_pair("0" * 16, "train", "Q?", "A long enough answer.")]
    only_val = [_pair("1" * 16, "val", "Q?", "A long enough answer.")]
    for examples in (only_train, only_val):
        try:
            prepare_streams_for_test(examples, "instruction", tmp_path)
        except Exception as error:  # noqa: BLE001 - assert the error type below
            assert type(error).__name__ == "DataError"
        else:
            raise AssertionError("expected DataError for a missing split")


def prepare_streams_for_test(examples, mode, output_dir):
    from tritkit.data.streams import prepare_streams

    return prepare_streams(
        examples, mode, vocab_size=300, output_dir=output_dir,
    )
