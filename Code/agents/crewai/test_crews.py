"""
Offline tests for the CrewAI examples (scripts and the researcher project).
No model server or network is needed: every crew runs on a fake LLM that returns a final answer at once.
"""
import os
import sys

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "researcher", "src"))

import pytest  # noqa: E402
from crewai import BaseLLM, Crew  # noqa: E402


class FakeLLM(BaseLLM):
    """Answers every call with a final answer and records the prompts it received."""

    calls: list = []

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        self.calls.append(messages)
        return "Thought: I now know the final answer\nFinal Answer: fake answer"

    def supports_function_calling(self):
        return False


def fake_llm():
    return FakeLLM(model="fake", calls=[])


class TestCommon:
    def test_llm_defaults(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        import crew_common
        llm = crew_common.make_llm()
        assert llm.model == "qwen/qwen3-1.7b"
        assert llm.base_url == "http://localhost:1234/v1"

    def test_llm_environment_override(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "some/other-model")
        monkeypatch.setenv("LLM_BASE_URL", "http://example.invalid:9999/v1")
        import crew_common
        llm = crew_common.make_llm()
        assert llm.model == "some/other-model"
        assert llm.base_url == "http://example.invalid:9999/v1"

    def test_web_search_tool_offline(self, monkeypatch):
        import ddgs
        import crew_common

        class FakeDDGS:
            def text(self, query, max_results=5):
                return [{"title": "T", "href": "http://x", "body": "about " + query}]

        monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
        out = crew_common.web_search.run(query="AI skills")
        assert "about AI skills" in out

    def test_web_search_tool_handles_failure(self, monkeypatch):
        import ddgs
        import crew_common

        class BrokenDDGS:
            def text(self, query, max_results=5):
                raise RuntimeError("offline")

        monkeypatch.setattr(ddgs, "DDGS", BrokenDDGS)
        assert crew_common.web_search.run(query="x").startswith("Search failed")


@pytest.mark.parametrize("module, n_agents, inputs", [
    ("crew_research_blogging_open_source", 3, {"year": "2030"}),
    ("crew_trip_planning_open_source", 2, None),
    ("crew_job_matching_open_source", 3,
     {"education": "BE Mechanical", "experience": "3 years CAD", "skills": "Python, FEA",
      "job_descriptions": "Simulation engineer; Data analyst"}),
])
class TestScripts:
    def test_builds(self, module, n_agents, inputs):
        crew = __import__(module).build_crew(llm=fake_llm())
        assert isinstance(crew, Crew)
        assert len(crew.agents) == n_agents
        assert len(crew.tasks) == n_agents
        assert all(t.expected_output for t in crew.tasks)

    def test_kickoff_offline(self, module, n_agents, inputs):
        llm = fake_llm()
        crew = __import__(module).build_crew(llm=llm)
        result = crew.kickoff(inputs=inputs) if inputs else crew.kickoff()
        assert result.raw == "fake answer"
        assert len(llm.calls) == n_agents  # one model call per task
        if inputs:
            sent = str(llm.calls)
            for value in inputs.values():
                assert value in sent  # the {placeholders} were filled in


class TestResearcherProject:
    def test_crew_builds_and_runs(self, monkeypatch, tmp_path):
        import researcher.crew as rc
        llm = fake_llm()
        monkeypatch.setattr(rc, "make_llm", lambda: llm)
        monkeypatch.chdir(tmp_path)  # the reporting task writes report.md into the working folder
        crew = rc.Researcher().crew()
        assert [a.role.strip() for a in crew.agents] == ["{topic} Senior Data Researcher",
                                                         "{topic} Reporting Analyst"]
        result = crew.kickoff(inputs={"topic": "AI LLMs", "current_year": "2030"})
        assert result.raw == "fake answer"
        assert (tmp_path / "report.md").exists()
        assert "AI LLMs" in str(llm.calls)

    def test_make_llm_defaults(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        import researcher.crew as rc
        llm = rc.make_llm()
        assert llm.model == "qwen/qwen3-1.7b"
        assert llm.base_url == "http://localhost:1234/v1"
