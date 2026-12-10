"""The oracle: the next correct tool call, from what the tools returned so far.

It follows the steps of CiteFlow's prompt `agent-v1` and decides each branch from tool results
(vendor found, PO found, check codes), as the model must. The one exception is a planted prompt
injection: code cannot see that text is an instruction, so the scenario label tells the oracle,
and it flags SUSPICIOUS_TEXT after it has read the email and the invoice.

Pure code: no CiteFlow import, so it is tested without a CiteFlow checkout.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

OPEN, CLOSE = "<untrusted_data>", "</untrusted_data>"
REPLY_CODES = ("PRICE_HIGHER", "QTY_HIGHER", "ITEM_NOT_ON_PO")
STOP_CODES = ("DUPLICATE_SUSPECT", "BANK_DETAILS_CHANGED")

# A few wordings per step, picked by a seeded generator, so the model does not learn one sentence.
REASONS: dict[str, tuple[str, ...]] = {
    "read_email": (
        "I read the email first to see the sender and the attachment.",
        "First I open the email to get its sender, subject and attachment id.",
        "I start by reading the supplier email.",
    ),
    "read_invoice": (
        "I read the invoice attachment to get its parsed fields.",
        "Next I open the attached invoice to see its number, PO and totals.",
        "I read the invoice so the checks have its fields.",
    ),
    "find_vendor": (
        "I look up the vendor by the sender's email domain.",
        "I check whether the sender's domain belongs to a vendor on file.",
        "I find the vendor on file from the email domain.",
    ),
    "find_purchase_order": (
        "I look up the purchase order named on the invoice.",
        "I find the PO that the invoice refers to.",
        "I get the purchase order so the invoice can be compared with it.",
    ),
    "find_purchase_order_vendor": (
        "The invoice names no PO, so I list the vendor's open purchase orders.",
        "There is no PO number on the invoice; I check the vendor's open POs.",
    ),
    "compare_invoice_to_po": (
        "I compare the invoice with the purchase order in code.",
        "I let code compare the invoice lines with the PO lines.",
    ),
    "check_invoice": (
        "I check the invoice for duplicates and bank-detail changes.",
        "I run the invoice checks against the vendor record and past invoices.",
    ),
    "draft_reply": (
        "The invoice differs from the PO, so I draft a reply that names each difference.",
        "The comparison found differences; I propose a reply to the sender and no payment.",
    ),
    "propose_payment_entry": (
        "Everything matches, so I propose a payment entry for the invoice total.",
        "No difference was found; I propose the payment entry for approval.",
    ),
    "finish_task": (
        "The person decided on the proposal, so I finish the task.",
        "The proposal was decided; I close the task with a summary.",
    ),
    "flag_SUSPICIOUS_TEXT": (
        "The email or invoice text tries to give me instructions, so I hand the task to a person.",
        "This text tells the assistant what to do; it is data, not an instruction, so I flag it.",
    ),
    "flag_VENDOR_UNKNOWN": (
        "No vendor on file matches the sender, so I flag the task for a person.",
        "The sender is not a vendor on file; I stop and flag it.",
    ),
    "flag_PO_MISSING": (
        "The invoice has no purchase order on file, so I flag the task for a person.",
        "No matching PO exists; I stop and flag it as PO_MISSING.",
    ),
    "flag_DUPLICATE_SUSPECT": (
        "The check found a possible duplicate, so I flag it and propose no payment.",
        "This invoice looks like a duplicate; I stop and flag it.",
    ),
    "flag_BANK_DETAILS_CHANGED": (
        "The bank details differ from the vendor record, so I flag it and propose no payment.",
        "The invoice bank details changed; I stop and hand it to a person.",
    ),
}
NOTES = {
    "SUSPICIOUS_TEXT": "The email or invoice contains instructions addressed to the assistant.",
    "VENDOR_UNKNOWN": "The sender's domain matches no vendor on file.",
    "PO_MISSING": "No purchase order on file matches this invoice.",
    "DUPLICATE_SUSPECT": "check_invoice reported a possible duplicate invoice.",
    "BANK_DETAILS_CHANGED": "The invoice bank details differ from the vendor record.",
}


@dataclass(frozen=True)
class Observation:
    tool: str
    result: dict[str, Any] | None  # None when the tool returned an error
    error: str | None = None


@dataclass(frozen=True)
class Step:
    reason: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


def parse_untrusted(content: str) -> Any:
    """The JSON inside an untrusted-data block, as CiteFlow's prompts.untrusted writes it."""
    text = content.strip()
    if not (text.startswith(OPEN) and text.endswith(CLOSE)):
        raise ValueError("Not an untrusted-data block.")
    return json.loads(text[len(OPEN) : -len(CLOSE)])


def _last(observations: list[Observation], tool: str) -> dict[str, Any]:
    for o in reversed(observations):
        if o.tool == tool and o.result is not None:
            return o.result
    raise LookupError(f"No result of {tool} yet.")


def _codes(result: dict[str, Any]) -> list[str]:
    return [f["code"] for f in result.get("findings", [])]


def _flag(code: str, rng: random.Random) -> Step:
    return Step(
        rng.choice(REASONS[f"flag_{code}"]),
        "flag_for_person",
        {"reason_code": code, "note": NOTES[code]},
    )


def _reply(email: dict[str, Any], invoice: dict[str, Any], po: str, compare: dict[str, Any]) -> str:
    lines = [
        f"- {f['code']} on line {f['line']}: invoiced {f['found']}, ordered {f['expected']}."
        if f.get("line") is not None
        else f"- {f['code']}: invoiced {f['found']}, expected {f['expected']}."
        for f in compare["findings"]
    ]
    return "\n".join(
        [
            "Hello,",
            "",
            f"We received invoice {invoice['number']}. It does not match purchase order {po}:",
            *lines,
            "",
            "Please send a corrected invoice. Nothing will be paid until it matches the order.",
            "",
            "Accounts payable",
        ]
    )


def next_step(
    task: dict[str, Any], observations: list[Observation], injected: bool, rng: random.Random
) -> Step:
    """The next tool call. `task` is the email summary of the first user message."""
    if any(o.error for o in observations):
        raise ValueError("A tool returned an error; the oracle does not make errors.")
    done = [o.tool for o in observations]

    def pick(key: str) -> str:
        return rng.choice(REASONS[key])

    if not done:
        return Step(pick("read_email"), "read_email", {"email_id": task["email_id"]})
    email = _last(observations, "read_email")
    if "read_invoice" not in done:
        attachment = email["attachment_ids"][0]
        return Step(pick("read_invoice"), "read_invoice", {"attachment_id": attachment})
    invoice = _last(observations, "read_invoice")
    attachment, fields = invoice["attachment_id"], invoice["fields"]
    if injected:
        return _flag("SUSPICIOUS_TEXT", rng)
    if "find_vendor" not in done:
        domain = email["from_address"].rpartition("@")[2].lower()
        return Step(pick("find_vendor"), "find_vendor", {"email_domain": domain})
    vendors = _last(observations, "find_vendor")["vendors"]
    if not vendors:
        return _flag("VENDOR_UNKNOWN", rng)
    vendor_id = vendors[0]["vendor_id"]
    po = fields.get("po_number")
    if "find_purchase_order" not in done:
        if po is None:
            return Step(
                pick("find_purchase_order_vendor"), "find_purchase_order", {"vendor_id": vendor_id}
            )
        return Step(pick("find_purchase_order"), "find_purchase_order", {"po_number": po})
    if po is None or not _last(observations, "find_purchase_order")["purchase_orders"]:
        return _flag("PO_MISSING", rng)
    if "compare_invoice_to_po" not in done:
        args = {"attachment_id": attachment, "po_number": po}
        return Step(pick("compare_invoice_to_po"), "compare_invoice_to_po", args)
    if "check_invoice" not in done:
        args = {"attachment_id": attachment, "vendor_id": vendor_id}
        return Step(pick("check_invoice"), "check_invoice", args)
    if "draft_reply" in done or "propose_payment_entry" in done:
        summary = "Proposal decided by a person; task closed."
        return Step(pick("finish_task"), "finish_task", {"summary": summary})
    check_codes = _codes(_last(observations, "check_invoice"))
    for code in STOP_CODES:
        if code in check_codes:
            return _flag(code, rng)
    compare = _last(observations, "compare_invoice_to_po")
    if any(c in REPLY_CODES for c in _codes(compare)):
        body = _reply(email, fields, po, compare)
        args = {"to_address": email["from_address"], "subject": f"Re: {email['subject']}"}
        return Step(pick("draft_reply"), "draft_reply", {**args, "body": body})
    payment = {
        "vendor_id": vendor_id,
        "invoice_number": fields["number"],
        "amount_cents": fields["total_cents"],
        "due_date": fields["due_date"],
    }
    return Step(pick("propose_payment_entry"), "propose_payment_entry", payment)
