import json
from dataclasses import replace

from src.agent import ResearchBriefAgent, ResearchTools
from src.agent.toolset import ResearchToolset, _web_passage_chunks
from src.llm import ToolCall, TurnResult
from src.models import BriefRequest
from src.observability import Tracer
from src.settings import Settings
from src.web_search import (
    WebContentResponse,
    WebSearchError,
    WebSearchHit,
    WebSearchResponse,
)


class SourceProvider:
    name = "exa"

    def __init__(self):
        self.read_urls = []
        self.allowed_domains = None

    def search(self, query, *, max_results, allowed_domains=None, **kwargs):
        self.allowed_domains = allowed_domains
        return WebSearchResponse(
            results=[
                WebSearchHit(
                    title="FastAPI Background Tasks",
                    url="https://fastapi.tiangolo.com/tutorial/background-tasks/",
                    published_date=None,
                    author=None,
                    snippet="The documentation describes small background tasks.",
                )
            ]
        )

    def read(self, url, *, query, allowed_domains=None):
        self.read_urls.append(url)
        return WebContentResponse(
            text="Long page content",
            highlights=(
                "For heavy background computation, use a larger tool such as Celery "
                "with a separate process or server.",
            ),
        )


class ScriptedProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self.offered = []

    def run_turn(self, system, messages, tools, *, tool_choice="auto"):
        self.offered.append([tool.name for tool in tools])
        self.calls += 1
        if self.calls == 1:
            calls = [
                ToolCall(
                    id="search",
                    name="search_sources",
                    arguments={"query": "FastAPI background tasks versus Celery"},
                )
            ]
            text = None
        elif self.calls == 2:
            calls = [
                ToolCall(
                    id="read", name="read_source", arguments={"source_id": "web-1"}
                )
            ]
            text = None
        else:
            calls = []
            text = (
                "# Decision Memo\n\nUse a separate worker for heavy computation "
                "[web-1:p1]."
            )
        return TurnResult(
            text=text,
            tool_calls=calls,
            input_tokens=20,
            output_tokens=10,
            model=self.model,
            stop_reason="tool_calls" if calls else "end",
        )


def test_engineering_brief_reads_and_cites_a_source_passage():
    settings = Settings(
        vector_store_backend="memory",
        anthropic_api_key=None,
        openai_api_key=None,
    )
    source_provider = SourceProvider()
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=source_provider
    )
    llm = ScriptedProvider()
    agent = ResearchBriefAgent(settings, tools, Tracer(settings), llm=llm)

    response = agent.run(
        BriefRequest(
            research_question="Should heavy work use FastAPI background tasks or Celery?",
            evidence_profile="engineering_docs",
        )
    )

    assert llm.offered[0] == ["search_sources"]
    assert "read_source" in llm.offered[1]
    assert source_provider.allowed_domains == settings.engineering_source_domains
    assert len(source_provider.read_urls) == 1
    assert response.cited_papers == []
    assert response.cited_web_passages[0].id == "web-1:p1"
    assert "[web-1:p1](https://fastapi.tiangolo.com" in response.final_brief
    assert response.web_read_diagnostics.succeeded == 1
    assert response.full_text_diagnostics.succeeded == 0


def test_web_passages_preserve_sentence_boundaries():
    chunks = _web_passage_chunks("First sentence. Second sentence is longer.", limit=22)
    assert chunks == ["First sentence.", "Second sentence is", "longer."]


def test_engineering_search_previews_are_not_citation_markers():
    settings = Settings(anthropic_api_key=None, openai_api_key=None)
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=SourceProvider()
    )
    toolset = ResearchToolset(
        tools,
        BriefRequest(
            research_question="Should heavy work use FastAPI tasks or Celery?",
            evidence_profile="engineering_docs",
        ),
    )
    content, _meta = toolset._web_search("FastAPI background tasks", 5)
    source = json.loads(content)["sources"][0]
    assert source["id"] == "web-1"
    assert "citation" not in source
    assert "read_source" in source["hint"]


def test_engineering_invalid_passage_gets_one_bounded_repair():
    class RepairingProvider(ScriptedProvider):
        def run_turn(self, system, messages, tools, *, tool_choice="auto"):
            result = super().run_turn(system, messages, tools, tool_choice=tool_choice)
            if self.calls == 3:
                return replace(
                    result,
                    text=(
                        "# Decision Memo\n\nUse a separate worker [web-1:p1]. "
                        "The queue has unlimited throughput [web-9:p1]."
                    ),
                )
            return result

    settings = Settings(anthropic_api_key=None, openai_api_key=None)
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=SourceProvider()
    )
    llm = RepairingProvider()
    response = ResearchBriefAgent(settings, tools, Tracer(settings), llm=llm).run(
        BriefRequest(
            research_question="Should heavy work use FastAPI tasks or Celery?",
            evidence_profile="engineering_docs",
        )
    )
    assert llm.calls == 4
    assert "web-9:p1" not in response.final_brief
    assert "[web-1:p1]" in response.final_brief
    assert response.token_cost_estimate.llm_call_count == 4
    assert response.warnings


def test_engineering_without_provider_abstains_without_arxiv_fallback():
    settings = Settings(anthropic_api_key=None, openai_api_key=None)
    tools = ResearchTools(settings, object(), object(), object())
    response = ResearchBriefAgent(settings, tools, Tracer(settings)).run(
        BriefRequest(
            research_question="Should this service use a separate worker?",
            evidence_profile="engineering_docs",
        )
    )
    assert "cannot support" in response.final_brief
    assert response.cited_papers == []
    assert response.warnings


def test_engineering_read_failure_abstains_and_reports_failure():
    class FailingReadProvider(SourceProvider):
        def read(self, url, *, query, allowed_domains=None):
            raise WebSearchError("contents unavailable")

    settings = Settings(
        agent_max_iterations=2, anthropic_api_key=None, openai_api_key=None
    )
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=FailingReadProvider()
    )
    response = ResearchBriefAgent(
        settings, tools, Tracer(settings), llm=ScriptedProvider()
    ).run(
        BriefRequest(
            research_question="Should heavy work use FastAPI tasks or Celery?",
            evidence_profile="engineering_docs",
        )
    )
    assert "cannot support" in response.final_brief
    assert response.web_read_diagnostics.failed == 1
    assert response.cited_web_passages == []
    assert response.warnings


def test_engineering_llm_failure_does_not_fall_back_to_arxiv():
    class FailingLLM:
        name = "fake"
        model = "fake-model"

        def run_turn(self, system, messages, tools, *, tool_choice="auto"):
            raise RuntimeError("provider unavailable")

    settings = Settings(anthropic_api_key=None, openai_api_key=None)
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=SourceProvider()
    )
    response = ResearchBriefAgent(
        settings, tools, Tracer(settings), llm=FailingLLM()
    ).run(
        BriefRequest(
            research_question="Should heavy work use FastAPI tasks or Celery?",
            evidence_profile="engineering_docs",
        )
    )
    assert "cannot support" in response.final_brief
    assert response.cited_papers == []
    assert response.warnings


def test_engineering_search_failure_is_visible_and_abstains():
    class FailingSearchProvider(SourceProvider):
        def search(self, query, *, max_results, allowed_domains=None, **kwargs):
            raise WebSearchError("search unavailable")

    settings = Settings(
        agent_max_iterations=1, anthropic_api_key=None, openai_api_key=None
    )
    tools = ResearchTools(
        settings, object(), object(), object(), web_search=FailingSearchProvider()
    )
    response = ResearchBriefAgent(
        settings, tools, Tracer(settings), llm=ScriptedProvider()
    ).run(
        BriefRequest(
            research_question="Should heavy work use FastAPI tasks or Celery?",
            evidence_profile="engineering_docs",
        )
    )
    assert "cannot support" in response.final_brief
    assert response.web_search_diagnostics.failed == 1
    assert response.cited_web_passages == []
