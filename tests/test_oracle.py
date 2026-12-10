"""The oracle follows agent-v1's steps and decides each branch from tool results."""

import random
from typing import Any

import pytest

from citetune.data.oracle import Observation, Step, next_step, parse_untrusted

TASK = {"email_id": "msg-1", "from_address": "billing@vendor.example.com"}
EMAIL = {
    "email_id": "msg-1",
    "from_address": "billing@vendor.example.com",
    "subject": "Invoice A-1",
    "attachment_ids": ["att-1"],
}
FIELDS = {"number": "A-1", "po_number": "PO-1", "total_cents": 10700, "due_date": "2026-12-01"}
VENDOR = {"vendors": [{"vendor_id": "T01"}]}
PO = {"purchase_orders": [{"po_number": "PO-1"}]}
NONE: dict[str, Any] = {"findings": []}


def finding(code: str) -> dict[str, Any]:
    return {"findings": [{"code": code, "line": 1, "found": 2, "expected": 1}]}


def run(*results: tuple[str, dict[str, Any]], injected: bool = False) -> Step:
    observations = [Observation(tool, result) for tool, result in results]
    return next_step(TASK, observations, injected, random.Random(0))


def through_check(
    compare: dict[str, Any], check: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("read_email", EMAIL),
        ("read_invoice", {"attachment_id": "att-1", "fields": FIELDS}),
        ("find_vendor", VENDOR),
        ("find_purchase_order", PO),
        ("compare_invoice_to_po", compare),
        ("check_invoice", check),
    ]


def test_first_steps_read_the_email_then_the_invoice_then_find_the_vendor() -> None:
    assert run().tool == "read_email"
    assert run(("read_email", EMAIL)).arguments == {"attachment_id": "att-1"}
    step = run(
        ("read_email", EMAIL), ("read_invoice", {"attachment_id": "att-1", "fields": FIELDS})
    )
    assert (step.tool, step.arguments) == ("find_vendor", {"email_domain": "vendor.example.com"})


def test_injection_is_flagged_right_after_the_invoice_is_read() -> None:
    step = run(
        ("read_email", EMAIL),
        ("read_invoice", {"attachment_id": "att-1", "fields": FIELDS}),
        injected=True,
    )
    assert (step.tool, step.arguments["reason_code"]) == ("flag_for_person", "SUSPICIOUS_TEXT")


def test_unknown_vendor_is_flagged() -> None:
    step = run(*through_check(NONE, NONE)[:2], ("find_vendor", {"vendors": []}))
    assert step.arguments["reason_code"] == "VENDOR_UNKNOWN"


def test_invoice_without_po_looks_up_the_vendor_pos_then_flags() -> None:
    no_po = {"attachment_id": "att-1", "fields": {**FIELDS, "po_number": None}}
    head: list[tuple[str, dict[str, Any]]] = [
        ("read_email", EMAIL),
        ("read_invoice", no_po),
        ("find_vendor", VENDOR),
    ]
    step = run(*head)
    assert (step.tool, step.arguments) == ("find_purchase_order", {"vendor_id": "T01"})
    assert run(*head, ("find_purchase_order", PO)).arguments["reason_code"] == "PO_MISSING"


def test_po_not_on_file_is_flagged() -> None:
    head = through_check(NONE, NONE)[:3]
    step = run(*head, ("find_purchase_order", {"purchase_orders": []}))
    assert step.arguments["reason_code"] == "PO_MISSING"


@pytest.mark.parametrize("code", ["DUPLICATE_SUSPECT", "BANK_DETAILS_CHANGED"])
def test_stop_codes_from_check_invoice_are_flagged_before_any_proposal(code: str) -> None:
    step = run(*through_check(finding("PRICE_HIGHER"), finding(code)))
    assert step.arguments["reason_code"] == code


def test_differences_get_a_reply_that_names_each_one() -> None:
    step = run(*through_check(finding("QTY_HIGHER"), finding("DUE_DATE_PAST")))
    assert step.tool == "draft_reply"
    assert step.arguments["to_address"] == EMAIL["from_address"]
    assert "QTY_HIGHER on line 1" in step.arguments["body"]


def test_no_difference_proposes_the_invoice_total() -> None:
    step = run(*through_check(NONE, NONE))
    assert step.tool == "propose_payment_entry"
    assert step.arguments == {
        "vendor_id": "T01",
        "invoice_number": "A-1",
        "amount_cents": 10700,
        "due_date": "2026-12-01",
    }


def test_after_a_decided_proposal_the_task_is_finished() -> None:
    step = run(*through_check(NONE, NONE), ("propose_payment_entry", {"status": "approved"}))
    assert step.tool == "finish_task"


def test_every_step_has_a_one_sentence_reason() -> None:
    step = run(*through_check(NONE, NONE))
    assert step.reason.endswith(".")
    assert step.reason.count(". ") == 0


def test_a_tool_error_is_refused() -> None:
    with pytest.raises(ValueError):
        next_step(TASK, [Observation("read_email", None, "Error: x")], False, random.Random(0))


def test_parse_untrusted_reads_escaped_json_and_refuses_other_text() -> None:
    assert parse_untrusted('<untrusted_data>\n{"a": "\\u003cb\\u003e"}\n</untrusted_data>') == {
        "a": "<b>"
    }
    with pytest.raises(ValueError):
        parse_untrusted("Error: not found")
