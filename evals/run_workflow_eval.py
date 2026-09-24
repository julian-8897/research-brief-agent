"""Paired live evaluation for backend-service implementation decisions.

Cases must be sanitised real decisions supplied by the team. This runner never
uses the synthetic arXiv fixtures or overwrites the release evidence of record.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.agent import ResearchBriefAgent, ResearchTools
from src.llm import UserMessage, build_llm_provider
from src.llm.pricing import estimate_token_cost, resolve_token_pricing
from src.models import BriefRequest
from src.observability import Tracer
from src.settings import Settings, get_settings
from src.web_search import (
    WebContentResponse,
    WebSearchResponse,
    build_web_search_provider,
)


class RecordingWebProvider:
    """Capture the agent's first search as the one-shot baseline's source pack."""

    def __init__(self, provider):
        self.provider = provider
        self.name = provider.name
        self.first_search: WebSearchResponse | None = None
        self.first_search_ms = 0.0

    def search(self, query: str, **kwargs: Any) -> WebSearchResponse:
        started = time.perf_counter()
        try:
            result = self.provider.search(query, **kwargs)
        finally:
            if self.first_search is None:
                self.first_search_ms += (time.perf_counter() - started) * 1000
        if self.first_search is None:
            self.first_search = result
        return result

    def read(self, url: str, **kwargs: Any) -> WebContentResponse:
        return self.provider.read(url, **kwargs)


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("every case needs a unique, non-empty id")
        seen.add(case_id)
        if (
            not isinstance(case.get("research_question"), str)
            or len(case["research_question"].strip()) < 8
        ):
            raise ValueError(f"{case_id}: research_question is missing")
        for key in ("constraints", "success_criteria", "source_domains"):
            values = case.get(key)
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(value, str) and value.strip() for value in values)
            ):
                raise ValueError(f"{case_id}: {key} needs a non-empty string list")
    return cases


def _baseline_prompt(request: BriefRequest, search: WebSearchResponse | None) -> str:
    sources = []
    for index, hit in enumerate(search.results[:5] if search else [], 1):
        sources.append(
            f"[web-{index}] {hit.title}\nURL: {hit.url}\nExcerpt: {hit.snippet}"
        )
    return (
        f"Decision question: {request.research_question}\n"
        f"Constraints: {'; '.join(request.constraints)}\n\n"
        "Initial search results:\n"
        + ("\n\n".join(sources) if sources else "No approved source was found.")
        + "\n\nWrite a concise recommendation, evidence, trade-offs, risks and "
        "uncertainty. Cite only the supplied [web-N] excerpts. If they do not "
        "support a decision, abstain."
    )


def _run_baseline(provider, settings: Settings, request: BriefRequest, recording):
    started = time.perf_counter()
    try:
        turn = provider.run_turn(
            "You are an evidence-grounded backend engineering decision assistant. "
            "Use only the provided search excerpts; do not claim to have read pages.",
            [UserMessage(_baseline_prompt(request, recording.first_search))],
            [],
            tool_choice="none",
        )
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
    elapsed_ms = (time.perf_counter() - started) * 1000
    pricing = resolve_token_pricing(settings, turn.model)
    return {
        "status": "completed" if turn.text and recording.first_search else "degraded",
        "brief": turn.text or "",
        "model": turn.model,
        "latency_ms": round(elapsed_ms + recording.first_search_ms, 3),
        "input_tokens": turn.input_tokens,
        "output_tokens": turn.output_tokens,
        "estimated_model_cost_usd": round(
            estimate_token_cost(
                pricing,
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
                cache_hit_input_tokens=turn.cache_hit_input_tokens,
                cache_miss_input_tokens=turn.cache_miss_input_tokens,
            ),
            8,
        ),
        "pricing_source": pricing.source,
        "exa_cost_usd": (
            recording.first_search.estimated_cost_usd if recording.first_search else 0.0
        ),
    }


def run_case(case: dict[str, Any], base_settings: Settings) -> dict[str, Any]:
    settings = replace(
        base_settings,
        engineering_source_domains=tuple(case["source_domains"]),
        vector_store_backend="memory",
    )
    llm = build_llm_provider(settings)
    web = build_web_search_provider(settings)
    if llm is None or web is None:
        raise RuntimeError("workflow evaluation requires LLM and Exa credentials")
    recording = RecordingWebProvider(web)
    tools = ResearchTools(
        settings=settings,
        arxiv_client=object(),
        embedder=object(),
        vector_store=object(),
        web_search=recording,
    )
    request = BriefRequest(
        research_question=case["research_question"],
        domain="backend services",
        constraints=case["constraints"],
        max_papers=5,
        evidence_profile="engineering_docs",
    )
    started = time.perf_counter()
    try:
        response = ResearchBriefAgent(settings, tools, Tracer(settings), llm=llm).run(
            request
        )
        agent_result: dict[str, Any] = {
            "status": "degraded" if response.warnings else "completed",
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "response": response.model_dump(mode="json"),
        }
    except Exception as exc:
        agent_result = {
            "status": "error",
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "error": str(exc),
        }
    source_pack = [
        {
            "id": f"web-{index}",
            "title": hit.title,
            "url": hit.url,
            "excerpt": hit.snippet,
        }
        for index, hit in enumerate(
            recording.first_search.results[:5] if recording.first_search else [], 1
        )
    ]
    return {
        "id": case["id"],
        "success_criteria": case["success_criteria"],
        "source_pack": source_pack,
        "agent": agent_result,
        "baseline": _run_baseline(llm, settings, request, recording),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--jsonl", type=Path, default=Path(".local/workflow-eval/attempts.jsonl")
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="Run one case once")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    if not args.smoke and len(cases) != 6:
        parser.error("the registered workflow evaluation requires six real cases")
    if not 1 <= args.repeats <= 3:
        parser.error("--repeats must be between one and three")
    settings = get_settings()
    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.jsonl.open("x", encoding="utf-8") as handle:
        for case in cases[:1] if args.smoke else cases:
            for attempt in range(1 if args.smoke else args.repeats):
                record = run_case(case, settings)
                record["attempt"] = attempt + 1
                handle.write(json.dumps(record) + "\n")
                handle.flush()


if __name__ == "__main__":
    main()
