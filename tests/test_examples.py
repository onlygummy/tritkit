from tritkit.data.examples import extract_examples


def test_pretraining_keeps_long_text_and_normalises_it():
    records = [
        {"text": "  " + "a" * 60 + "  ", "split": "train"},
        {"text": "too short", "split": "train"},
        {"text": "   ", "split": "train"},
    ]
    examples, dropped, skipped = extract_examples(records, "pretraining")
    assert len(examples) == 1
    assert examples[0].kind == "text"
    assert examples[0].text == "a" * 60
    assert examples[0].split == "train"
    assert dropped == {"empty": 1, "short": 1, "duplicate": 0}
    assert skipped == 0


def test_pretraining_duplicate_is_dropped_and_other_modes_are_skipped():
    long_text = "a" * 60
    records = [
        {"text": long_text},
        {"text": long_text},
        {"question": "q", "answer": "a" * 20},
    ]
    examples, dropped, skipped = extract_examples(records, "pretraining")
    assert len(examples) == 1
    assert dropped["duplicate"] == 1
    assert skipped == 1


def test_instruction_uses_question_answer_and_rejects_short_answers():
    records = [
        {"question": "What is 2+2?", "answer": "It is four, obviously.",
         "split": "train"},
        {"question": "What is 2+3?", "answer": "five",
         "split": "train"},
        {"question": "Q", "answer": "an answer that is long enough",
         "split": "val"},
    ]
    examples, dropped, skipped = extract_examples(records, "instruction")
    assert {example.split for example in examples} == {"train", "val"}
    assert dropped["short"] == 1
    assert skipped == 0
    assert all(example.kind == "pair" for example in examples)


def test_instruction_output_shape_combines_instruction_and_input():
    record = {
        "instruction": "Translate to French",
        "input": "hello there",
        "output": "bonjour tout le monde",
        "split": "train",
    }
    examples, dropped, _ = extract_examples([record], "instruction")
    assert dropped == {"empty": 0, "short": 0, "duplicate": 0}
    assert examples[0].question == "Translate to French\nhello there"
    assert examples[0].answer == "bonjour tout le monde"


def test_reasoning_keeps_the_thinking_field_but_instruction_ignores_it():
    record = {
        "question": "What is 2+2?",
        "thinking": "two plus two",
        "answer": "Four, because two and two make four.",
        "split": "train",
    }
    reasoning, _, _ = extract_examples([record], "reasoning")
    instruction, _, _ = extract_examples([record], "instruction")
    assert reasoning[0].thinking == "two plus two"
    assert instruction[0].thinking == ""
    assert reasoning[0].id != instruction[0].id


def test_chat_extraction_keeps_roles_reasoning_and_tool_calls():
    record = {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What time is it?"},
            {"role": "assistant", "content": "", "reasoning": "Use the clock tool.",
             "tool_calls": [{"id": "1", "name": "clock", "arguments": {}}]},
            {"role": "tool", "content": "12:00"},
            {"role": "assistant", "content": "It is noon."},
        ],
        "split": "train",
    }
    examples, dropped, _ = extract_examples([record], "messages")
    assert dropped == {"empty": 0, "short": 0, "duplicate": 0}
    example = examples[0]
    assert example.kind == "chat"
    assert [m.role for m in example.messages] == [
        "system", "user", "assistant", "tool", "assistant"
    ]
    assert example.messages[2].reasoning == "Use the clock tool."
    assert '"name": "clock"' in example.messages[2].tool_calls


def test_chat_with_no_assistant_content_is_empty():
    record = {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "  "},
    ]}
    examples, dropped, _ = extract_examples([record], "messages")
    assert examples == []
    assert dropped["empty"] == 1


def test_chat_with_short_assistant_answer_is_short():
    record = {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]}
    examples, dropped, _ = extract_examples([record], "messages")
    assert examples == []
    assert dropped["short"] == 1


def test_content_parts_are_joined():
    record = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "first"},
                                      {"type": "text", "text": "second"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "answer text here"}]},
    ]}
    examples, _, _ = extract_examples([record], "messages")
    assert examples[0].messages[0].content == "first\nsecond"
    assert examples[0].messages[1].content == "answer text here"


def test_ids_are_sorted_deterministically_regardless_of_input_order():
    records = [
        {"question": "q1", "answer": "first long answer", "split": "train"},
        {"question": "q2", "answer": "second long answer", "split": "train"},
    ]
    one, _, _ = extract_examples(records, "instruction")
    two, _, _ = extract_examples(list(reversed(records)), "instruction")
    assert [example.id for example in one] == [example.id for example in two]
    assert [example.question for example in one] == [example.question for example in two]
