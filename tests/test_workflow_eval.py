import json

import pytest

from evals.run_workflow_eval import load_cases
from evals.workflow_report import (
    blinded_packets,
    operational_summary,
    percentile,
    review_summary,
    unblind_reviews,
    validate_review_coverage,
)


def test_workflow_cases_require_real_decision_fields(tmp_path):
    path = tmp_path / "cases.jsonl"
    case = {
        "id": "queue-choice",
        "research_question": "Should this service use a task queue?",
        "constraints": ["jobs may take several minutes"],
        "success_criteria": ["recommendation addresses job durability"],
        "source_domains": ["fastapi.tiangolo.com", "docs.celeryq.dev"],
    }
    path.write_text(json.dumps(case) + "\n")
    assert load_cases(path) == [case]
    case["source_domains"] = []
    path.write_text(json.dumps(case) + "\n")
    with pytest.raises(ValueError, match="source_domains"):
        load_cases(path)


def test_workflow_report_counts_failures_without_hiding_them_as_success():
    attempts = [
        {
            "id": "one",
            "attempt": 1,
            "success_criteria": ["addresses durability"],
            "source_pack": [],
            "agent": {
                "status": "completed",
                "latency_ms": 10,
                "response": {
                    "final_brief": "agent text",
                    "token_cost_estimate": {"estimated_cost_usd": 0.1},
                    "web_search_diagnostics": {"estimated_cost_usd": 0.02},
                    "web_read_diagnostics": {"estimated_cost_usd": 0.01},
                },
            },
            "baseline": {
                "status": "completed",
                "brief": "baseline text",
                "latency_ms": 5,
                "estimated_model_cost_usd": 0.03,
                "exa_cost_usd": 0.02,
            },
        },
        {
            "id": "one",
            "attempt": 2,
            "success_criteria": [],
            "source_pack": [],
            "agent": {"status": "error", "latency_ms": 20},
            "baseline": {"status": "error"},
        },
    ]
    summary = operational_summary(attempts)
    assert summary["agent"]["errors"] == 1
    assert summary["agent"]["costed_attempts"] == 1
    assert summary["agent"]["mean_estimated_model_cost_usd"] == 0.1
    assert summary["agent"]["p95_latency_ms"] == pytest.approx(19.5)
    packets, keys = blinded_packets(attempts)
    assert len(packets) == len(keys) == 1
    assert {packets[0]["A"], packets[0]["B"]} == {"agent text", "baseline text"}
    assert "agent" not in packets[0]


def test_review_summary_counts_claim_disagreement_as_unsupported():
    reviews = [
        {
            "case_id": "one",
            "reviewer_id": "r1",
            "preferred": "agent",
            "claims": [
                {
                    "system": "agent",
                    "claim_id": "c1",
                    "consequential": True,
                    "verdict": "supported",
                }
            ],
        },
        {
            "case_id": "one",
            "reviewer_id": "r2",
            "preferred": "agent",
            "claims": [
                {
                    "system": "agent",
                    "claim_id": "c1",
                    "consequential": True,
                    "verdict": "unsupported",
                }
            ],
        },
    ]
    summary = review_summary(reviews)
    assert summary["agent_preferred_cases"] == 1
    assert summary["claim_support"]["agent"]["supported_fraction"] == 0
    assert percentile([], 0.95) is None


def test_review_labels_are_unblinded_only_for_reporting():
    reviews = [
        {
            "case_id": "one",
            "reviewer_id": "r1",
            "preferred_label": "B",
            "A_usefulness": 2,
            "B_usefulness": 4,
            "A_uncertainty_ok": False,
            "B_uncertainty_ok": True,
            "claims": [
                {
                    "label": "B",
                    "claim_id": "c1",
                    "consequential": True,
                    "verdict": "supported",
                }
            ],
        }
    ]
    result = unblind_reviews(
        reviews, [{"case_id": "one", "A": "baseline", "B": "agent"}]
    )
    assert result[0]["preferred"] == "agent"
    summary = review_summary(result)
    assert summary["usefulness_median"]["agent"] == 4
    assert summary["claim_support"]["agent"]["supported"] == 1


def test_review_coverage_requires_every_sentence():
    packet = {
        "case_id": "one",
        "sentences": {
            "A": [{"claim_id": "A-s1", "text": "First claim."}],
            "B": [{"claim_id": "B-s1", "text": "Second claim."}],
        },
    }
    review = {
        "case_id": "one",
        "claims": [{"claim_id": "A-s1", "consequential": True}],
    }
    with pytest.raises(ValueError, match="every packet sentence"):
        validate_review_coverage([review], [packet])
    review["claims"].append({"claim_id": "B-s1", "consequential": False})
    validate_review_coverage([review], [packet])
