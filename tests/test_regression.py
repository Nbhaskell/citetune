from citetune.regression import PROMPTS, chat_request, file_name, passed, render


def test_prompts_have_unique_ids_and_text() -> None:
    ids = [p["id"] for p in PROMPTS]
    assert len(ids) == len(set(ids)) >= 10
    assert all(p["prompt"].strip() for p in PROMPTS)


def test_chat_request_is_fixed_and_without_tools() -> None:
    req = chat_request("m:1", "Hi")
    assert req["messages"] == [{"role": "user", "content": "Hi"}]
    assert req["think"] is False and req["stream"] is False and "tools" not in req
    assert req["options"]["temperature"] == 0 and req["options"]["seed"] == 0


def test_passed_needs_every_expected_text_case_blind() -> None:
    assert passed("The answer is 391.", ["391"]) is True
    assert passed("Paris is the capital", ["paris", "capital"]) is True
    assert passed("Lyon", ["paris"]) is False
    assert passed("anything", []) is None


def test_file_name_is_safe() -> None:
    assert file_name("citetune-base:4b") == "citetune-base-4b.json"


def test_render_shows_answers_side_by_side_with_checks() -> None:
    p = PROMPTS[0]
    runs = {
        "a:1": {p["id"]: {"answer": "x | y\nz", "seconds": 1.0}},
        "b:1": {p["id"]: {"answer": "", "seconds": 2.0}},
    }
    text = render(runs)
    assert "a:1" in text and "b:1" in text and p["id"] in text
    assert "x \\| y<br>z" in text  # pipes and newlines must not break the table
