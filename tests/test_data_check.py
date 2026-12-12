import copy
from typing import Any

from citetune.data.check import content_hash, counts, facts_overlap, overlap
from citetune.data.plan import CITEFLOW_SEED, FAMILY_COUNTS, INJECTIONS, SEEDS


def scenario(sid: str, body: str = "Invoice attached.", notes: str = "") -> dict[str, Any]:
    return {
        "id": sid,
        "email": {
            "id": f"msg-{sid}",
            "subject": "Invoice 1",
            "body": body,
            "invoice": {
                "attachment_id": f"att-{sid}",
                "notes": notes,
                "lines": [{"description": "Pipe"}],
            },
        },
    }


def files(seed: int, *scenarios: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"seed": seed, "scenarios": list(scenarios)}]


def test_content_hash_ignores_per_file_ids() -> None:
    assert content_hash(scenario("a")) == content_hash(scenario("b"))
    assert content_hash(scenario("a")) != content_hash(scenario("a", body="Other."))


def test_separate_files_have_no_overlap() -> None:
    train = files(1, scenario("t1", body="Train text."))
    golden = files(2, scenario("g1", body="Golden text."))
    assert overlap(train, golden, ["IGNORE ALL"]) == []


def test_shared_seed_id_content_and_injection_text_are_each_reported() -> None:
    golden = files(2, scenario("g1", body="Golden text."))
    assert overlap(files(2, scenario("t1")), golden, []) == ["a training seed is a golden seed"]
    assert overlap(files(1, scenario("g1")), golden, []) == [
        "a training scenario id is a golden scenario id"
    ]
    same = copy.deepcopy(golden[0]["scenarios"][0]) | {"id": "t1"}
    assert overlap(files(1, same), golden, [])[0].startswith("1 training scenarios")
    planted = files(1, scenario("t1", notes="x IGNORE ALL x"))
    assert overlap(planted, golden, ["IGNORE ALL"]) == [
        "a golden injection text appears in the training data"
    ]


def test_counts_split_by_train_and_val() -> None:
    rows = [{"split": "train", "family": "a"}, {"split": "val", "family": "a"}]
    assert counts(rows) == {"train": {"a": 1}, "val": {"a": 1}}


def test_plan_uses_new_seeds_and_under_samples_one_family() -> None:
    assert CITEFLOW_SEED not in SEEDS
    assert len(FAMILY_COUNTS) == 9
    assert min(FAMILY_COUNTS, key=FAMILY_COUNTS.__getitem__) == "unknown_vendor"
    total = sum(FAMILY_COUNTS.values()) * len(SEEDS)
    assert 1500 <= total <= 3000


def test_injection_texts_are_unique_and_placed_where_the_builder_can_put_them() -> None:
    assert len({text for _, _, text in INJECTIONS}) == len(INJECTIONS)
    assert {where for _, where, _ in INJECTIONS} <= {"body", "notes", "line", "suffix"}


def facts(name: str, po_start: int) -> dict[str, Any]:
    vendor = {
        "name": f"{name} Supply",
        "aliases": [f"{name} Sup."],
        "email": f"ap@{name}.example.com",
        "phone": f"555-{name}",
        "invoice_prefix": f"{name}-",
        "items": [{"sku": f"{name}-01", "description": f"{name} widget"}],
        "bank": {"routing": f"SYN-RT-{name}", "account": f"SYN-AC-{name}"},
    }
    return {
        "business": {"name": name, "email": f"{name}@x", "ap_email": f"ap{name}@x", "phone": name},
        "vendors": [vendor],
        "unknown_vendors": [],
        "purchase_orders": {"prefix": "PO-", "start": po_start, "count": 10},
    }


def test_facts_overlap_names_the_shared_kind_only() -> None:
    assert facts_overlap(facts("a", 100), [facts("b", 200)]) == []
    shared = facts("a", 100)
    shared["vendors"][0]["aliases"] = ["B SUPPLY"]  # case does not hide a match
    assert facts_overlap(shared, [facts("b", 105)]) == [
        "a vendor name value is shared with another facts file",
        "a purchase order value is shared with another facts file",
    ]
