"""Create blinded review packets and a bounded workflow-evaluation report."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unblind_reviews(reviews: list[dict], keys: list[dict]) -> list[dict]:
    mapping = {row["case_id"]: {"A": row["A"], "B": row["B"]} for row in keys}
    unblinded = []
    for review in reviews:
        case_id = review["case_id"]
        labels = mapping.get(case_id)
        if labels is None:
            raise ValueError(f"{case_id}: missing packet key")
        result = dict(review)
        preferred = result.pop("preferred_label")
        if preferred not in {"A", "B", "tie"}:
            raise ValueError(f"{case_id}: preferred_label must be A, B or tie")
        result["preferred"] = labels[preferred] if preferred in labels else "tie"
        for label, system in labels.items():
            for field in ("usefulness", "uncertainty_ok"):
                result[f"{system}_{field}"] = result.pop(f"{label}_{field}", None)
        result["claims"] = [
            {**claim, "system": labels[claim["label"]]}
            for claim in review.get("claims", [])
        ]
        unblinded.append(result)
    return unblinded


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def operational_summary(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    systems = {}
    for system in ("agent", "baseline"):
        results = [attempt[system] for attempt in attempts]
        completed = [item for item in results if item.get("status") == "completed"]
        latencies = [
            float(item["latency_ms"])
            for item in results
            if isinstance(item.get("latency_ms"), int | float)
        ]
        model_costs = []
        exa_costs = []
        for item in results:
            if system == "agent":
                response = item.get("response")
                if response is None:
                    continue
                model_costs.append(
                    float(
                        (response.get("token_cost_estimate") or {}).get(
                            "estimated_cost_usd", 0
                        )
                    )
                )
                exa_costs.append(
                    float(
                        (response.get("web_search_diagnostics") or {}).get(
                            "estimated_cost_usd", 0
                        )
                    )
                    + float(
                        (response.get("web_read_diagnostics") or {}).get(
                            "estimated_cost_usd", 0
                        )
                    )
                )
            else:
                if "estimated_model_cost_usd" in item:
                    model_costs.append(float(item["estimated_model_cost_usd"]))
                    exa_costs.append(float(item.get("exa_cost_usd", 0)))
        systems[system] = {
            "attempts": len(results),
            "completed": len(completed),
            "degraded": sum(item.get("status") == "degraded" for item in results),
            "errors": sum(item.get("status") == "error" for item in results),
            "failure_rate": (len(results) - len(completed)) / len(results)
            if results
            else None,
            "p50_latency_ms": percentile(latencies, 0.5),
            "p95_latency_ms": percentile(latencies, 0.95),
            "costed_attempts": len(model_costs),
            "mean_estimated_model_cost_usd": sum(model_costs) / len(model_costs)
            if model_costs
            else None,
            "mean_exa_cost_usd": sum(exa_costs) / len(exa_costs) if exa_costs else None,
        }
    return systems


def review_summary(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    preferences: dict[str, list[str]] = defaultdict(list)
    claims: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    usefulness: dict[str, list[float]] = defaultdict(list)
    uncertainty: dict[str, list[bool]] = defaultdict(list)
    for review in reviews:
        case_id = str(review["case_id"])
        preferred = review["preferred"]
        if preferred not in {"agent", "baseline", "tie"}:
            raise ValueError(f"{case_id}: invalid preference")
        preferences[case_id].append(preferred)
        for system in ("agent", "baseline"):
            score = review.get(f"{system}_usefulness")
            if score is not None:
                if (
                    isinstance(score, bool)
                    or not isinstance(score, int | float)
                    or not 1 <= score <= 5
                ):
                    raise ValueError(f"{case_id}: {system}_usefulness must be 1-5")
                usefulness[system].append(float(score))
            uncertainty_ok = review.get(f"{system}_uncertainty_ok")
            if uncertainty_ok is not None:
                if not isinstance(uncertainty_ok, bool):
                    raise ValueError(
                        f"{case_id}: {system}_uncertainty_ok must be boolean"
                    )
                uncertainty[system].append(uncertainty_ok)
        for claim in review.get("claims", []):
            if not claim.get("consequential"):
                continue
            verdict = claim["verdict"]
            if verdict not in {"supported", "unsupported", "contradicted"}:
                raise ValueError(f"{case_id}: invalid claim verdict")
            key = (case_id, claim["system"], claim["claim_id"])
            claims[key].append(verdict)
    agent_wins = 0
    for votes in preferences.values():
        agent_wins += votes.count("agent") > len(votes) / 2
    support = {}
    for system in ("agent", "baseline"):
        verdicts = []
        for (_, claim_system, _), votes in claims.items():
            if claim_system != system:
                continue
            # Unresolved disagreement cannot be counted as supported.
            verdicts.append(
                max(set(votes), key=votes.count)
                if votes.count(max(set(votes), key=votes.count)) > len(votes) / 2
                else "unsupported"
            )
        support[system] = {
            "consequential_claims": len(verdicts),
            "supported": verdicts.count("supported"),
            "contradicted": verdicts.count("contradicted"),
            "supported_fraction": verdicts.count("supported") / len(verdicts)
            if verdicts
            else None,
        }
    return {
        "reviewed_cases": len(preferences),
        "reviewers": len({review["reviewer_id"] for review in reviews}),
        "agent_preferred_cases": agent_wins,
        "claim_support": support,
        "usefulness_median": {
            system: median(usefulness[system]) if usefulness[system] else None
            for system in ("agent", "baseline")
        },
        "uncertainty_ok": {
            system: (sum(uncertainty[system]), len(uncertainty[system]))
            for system in ("agent", "baseline")
        },
    }


def pilot_summary(pilot: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "participants": len({entry["participant_id"] for entry in pilot}),
        "decisions": len(pilot),
        "abandoned": sum(bool(entry.get("abandoned")) for entry in pilot),
        "corrected": sum(bool(entry.get("corrections")) for entry in pilot),
        "would_use_again": sum(entry.get("would_use_again") is True for entry in pilot),
        "influenced_decision": sum(
            entry.get("influenced_decision") is True for entry in pilot
        ),
    }


def blinded_packets(attempts: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    packets, keys = [], []
    for attempt in attempts:
        if attempt.get("attempt") != 1:
            continue
        agent_brief = (attempt["agent"].get("response") or {}).get("final_brief", "")
        baseline_brief = attempt["baseline"].get("brief", "")
        agent_first = (
            int(hashlib.sha256(attempt["id"].encode()).hexdigest(), 16) % 2 == 0
        )
        order = ("agent", "baseline") if agent_first else ("baseline", "agent")
        briefs = {"agent": agent_brief, "baseline": baseline_brief}
        packets.append(
            {
                "case_id": attempt["id"],
                "success_criteria": attempt["success_criteria"],
                "A": briefs[order[0]],
                "B": briefs[order[1]],
                "sentences": {
                    label: review_sentences(briefs[system], label)
                    for label, system in zip(("A", "B"), order, strict=True)
                },
                "initial_sources": attempt["source_pack"],
                "cited_source_passages": (
                    (attempt["agent"].get("response") or {}).get(
                        "cited_web_passages", []
                    )
                ),
            }
        )
        keys.append({"case_id": attempt["id"], "A": order[0], "B": order[1]})
    return packets, keys


def review_sentences(brief: str, label: str) -> list[dict[str, str]]:
    sentences = []
    for line in brief.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("|---"):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if sentence.strip():
                sentences.append(
                    {"claim_id": f"{label}-s{len(sentences) + 1}", "text": sentence}
                )
    return sentences


def validate_review_coverage(reviews: list[dict], packets: list[dict]) -> None:
    expected = {
        packet["case_id"]: {
            sentence["claim_id"]
            for label in ("A", "B")
            for sentence in packet["sentences"][label]
        }
        for packet in packets
    }
    for review in reviews:
        case_id = review["case_id"]
        claims = review.get("claims", [])
        actual = [claim["claim_id"] for claim in claims]
        if len(actual) != len(set(actual)) or set(actual) != expected.get(case_id):
            raise ValueError(
                f"{case_id}: review must classify every packet sentence once"
            )


def render_report(attempts: list[dict], reviews: list[dict], pilot: list[dict]) -> str:
    operational = operational_summary(attempts)
    human = review_summary(reviews)
    usage = pilot_summary(pilot)
    lines = [
        "# Backend decision workflow evaluation",
        "",
        f"Cases: {len({attempt['id'] for attempt in attempts})}; paired attempts: {len(attempts)}.",
        "Model spend is estimated from measured tokens and dated tariffs; Exa cost is provider-reported.",
        "",
        "| System | Completed | Degraded | Errors | Failure rate | p50 ms | p95 ms | Mean model USD | Mean Exa USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in operational.items():
        lines.append(
            f"| {name} | {data['completed']}/{data['attempts']} | {data['degraded']} | "
            f"{data['errors']} | {_fmt(data['failure_rate'], 3)} | "
            f"{_fmt(data['p50_latency_ms'])} | "
            f"{_fmt(data['p95_latency_ms'])} | "
            f"{_fmt(data['mean_estimated_model_cost_usd'], 5)} | "
            f"{_fmt(data['mean_exa_cost_usd'], 5)} |"
        )
    lines.extend(
        [
            "",
            "## Human review",
            "",
            f"Reviewers: {human['reviewers']}; cases reviewed: {human['reviewed_cases']}.",
            f"Agent preferred on {human['agent_preferred_cases']} reviewed cases.",
        ]
    )
    for name, data in human["claim_support"].items():
        lines.append(
            f"- {name}: {data['supported']}/{data['consequential_claims']} "
            f"consequential claims supported; {data['contradicted']} contradicted."
        )
        correct, total = human["uncertainty_ok"][name]
        lines.append(
            f"- {name}: median usefulness {_fmt(human['usefulness_median'][name])}/5; "
            f"appropriate uncertainty {correct}/{total} reviews."
        )
    agent_claims = human["claim_support"]["agent"]
    if human["reviewed_cases"] == 6 and agent_claims["consequential_claims"]:
        passed = (
            human["agent_preferred_cases"] >= 5
            and agent_claims["supported_fraction"] >= 0.9
            and agent_claims["contradicted"] == 0
        )
        lines.append(
            f"Predeclared workflow threshold met: {'yes' if passed else 'no'}."
        )
    else:
        lines.append(
            "Predeclared workflow threshold: pending complete six-case review."
        )
    lines.extend(
        [
            "",
            "## Internal pilot",
            "",
            f"Participants: {usage['participants']}; decisions: {usage['decisions']}; "
            f"abandoned: {usage['abandoned']}; corrected: {usage['corrected']}; "
            f"influenced a decision: {usage['influenced_decision']}; "
            f"would use again: {usage['would_use_again']}.",
            "",
            "These small-sample results describe this workflow and configuration only.",
        ]
    )
    if pilot:
        lines.extend(
            [
                "",
                "| Case | Chosen approach | Reported effect |",
                "|---|---|---|",
            ]
        )
        for entry in pilot:
            case_id = str(entry.get("case_id", "")).replace("|", "\\|")
            chosen = str(entry.get("chosen_approach", "not recorded")).replace(
                "|", "\\|"
            )
            effect = str(entry.get("impact_note", "not recorded")).replace("|", "\\|")
            lines.append(f"| {case_id} | {chosen} | {effect} |")
    return "\n".join(lines) + "\n"


def _fmt(value: float | None, decimals: int = 1) -> str:
    return "-" if value is None else f"{value:.{decimals}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--review-key", type=Path)
    parser.add_argument("--review-packets", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--packet-key", type=Path)
    args = parser.parse_args()
    if bool(args.packets) != bool(args.packet_key):
        parser.error("--packets and --packet-key must be supplied together")
    attempts = load_jsonl(args.attempts)
    reviews = load_jsonl(args.reviews)
    if reviews:
        if args.review_key is None or args.review_packets is None:
            parser.error(
                "--review-key and --review-packets are required with --reviews"
            )
        validate_review_coverage(reviews, load_jsonl(args.review_packets))
        reviews = unblind_reviews(reviews, load_jsonl(args.review_key))
    pilot = load_jsonl(args.pilot)
    targets = [args.markdown]
    if args.packets:
        targets.extend([args.packets, args.packet_key])
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        parser.error(f"output exists; choose a new path: {', '.join(existing)}")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_report(attempts, reviews, pilot))
    if args.packets:
        packets, keys = blinded_packets(attempts)
        for path, rows in ((args.packets, packets), (args.packet_key, keys)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
