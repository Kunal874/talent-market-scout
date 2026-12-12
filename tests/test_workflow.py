from datetime import date

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.agent import build_graph
from scout.analysis import measure, normalize_salary
from scout.jobs import Greenhouse
from scout.schemas import ExtractedSkills, Extraction, Posting, SearchResult, TitleChoice


def ad(number=1, salary=None, skill="SQL, Postgres and PostgreSQL"):
    return Posting(
        id=str(number),
        title="Data Analyst",
        employer="Example",
        location="New York, NY",
        url=f"https://example.com/jobs/{number}",
        published=date(2026, 12, 1),
        description=skill,
        salary=salary,
    )


class Model:
    def bind_tools(self, tools):
        self.tool_name = tools[0].name
        return self

    def with_structured_output(self, schema, **kwargs):
        assert schema in (Extraction, TitleChoice)
        return self

    def invoke(self, messages):
        if "title_variant" in messages[-1].content:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": {"title_variant": 0},
                        "id": "tool-1",
                    }
                ],
            )
        if '"allowed_titles"' in messages[-1].content:
            return TitleChoice(index=0)
        import json

        return Extraction(
            items=[
                ExtractedSkills(id=item["id"], skills=["SQL"]) for item in json.loads(messages[-1].content)
            ]
        )


def run_input(text):
    return {"request": text, "as_of": date(2026, 12, 12), "notes": []}


def test_clear_request_routes_directly():
    graph = build_graph(Model(), lambda *_: SearchResult(postings=[ad()]))
    result = graph.invoke(run_input("Data Analyst, New York"), {"configurable": {"thread_id": "clear"}})
    assert not result.get("__interrupt__")
    assert result["brief"].notes.postings_analyzed == 1
    assert result["attempt"] == 2


def test_ambiguous_request_resumes_on_same_thread_and_caps_broadening():
    def search(request, plan, query):
        return SearchResult(postings=[ad(), ad(2)] if plan.round else [ad()])

    graph = build_graph(Model(), search)
    config = {"configurable": {"thread_id": "ambiguous"}}
    paused = graph.invoke(run_input("Engineer, Texas"), config)
    questions = paused["__interrupt__"][0].value
    assert [entry["field"] for entry in questions] == ["role", "location"]
    result = graph.invoke(Command(resume={"role": "Software Engineer", "location": "Austin, TX"}), config)
    brief = result["brief"]
    assert (brief.role, brief.location) == ("Software Engineer", "Austin, TX")
    assert brief.notes.postings_analyzed == 2
    assert len(brief.notes.searches) == 3
    assert brief.notes.clarification[0].answer == "Software Engineer"


def test_vague_answers_finish_without_assuming_a_market():
    graph = build_graph(Model(), lambda *_: pytest.fail("Unresolved scope must not be searched"))
    config = {"configurable": {"thread_id": "vague"}}
    graph.invoke(run_input("Engineer, Texas"), config)
    run = graph.invoke(Command(resume={"role": "any", "location": ""}), config)
    assert run["brief"].notes.postings_analyzed == 0
    assert run["brief"].notes.clarification[1].answer == ""


def test_known_skills_are_deduped_and_salary_counts_use_eligible_currency():
    posts = [
        ad(1, normalize_salary("Base salary: USD $40 - $50 per hour", "USD")),
        ad(2, normalize_salary("Annual base salary: $100,000 - $120,000", "USD")),
        ad(3, normalize_salary("Annual base salary: CAD $100,000 - $120,000", "USD")),
        ad(4),
    ]
    metrics = measure(
        posts,
        {post.id: ["SQL", "Postgres", "PostgreSQL", "Kitchen sink"] for post in posts},
        date(2026, 12, 12),
        "USD",
    )
    assert metrics.skills == {"PostgreSQL": 4, "SQL": 4}
    assert metrics.salary.disclosed == 3
    assert metrics.salary.comparable == 2
    assert metrics.salary.median == 101800
    assert metrics.salary.q1 == 97700
    assert metrics.salary.q3 == 105900


def test_large_posting_set_is_batched_without_dropping_ids():
    class CountingModel(Model):
        def __init__(self):
            self.sizes = []

        def invoke(self, messages):
            if all(key not in messages[-1].content for key in ("title_variant", "allowed_titles")):
                import json

                self.sizes.append(len(json.loads(messages[-1].content)))
            return super().invoke(messages)

    model = CountingModel()
    graph = build_graph(model, lambda *_: SearchResult(postings=[ad(i) for i in range(205)]))
    result = graph.invoke(run_input("Data Analyst, New York"), {"configurable": {"thread_id": "large"}})
    assert sum(model.sizes) == 205
    assert max(model.sizes) <= 20
    assert result["brief"].notes.postings_analyzed == 205


@pytest.mark.parametrize("failure", [429, 503, "timeout"])
def test_public_api_failures_are_reported(failure):
    def respond(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("deadline", request=request)
        return httpx.Response(failure)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source = Greenhouse(client, ("stripe",))
        graph = build_graph(Model(), source.search)
        result = graph.invoke(run_input("Data Analyst, New York"), {"configurable": {"thread_id": "error"}})
    brief = result["brief"]
    assert brief.notes.postings_analyzed == 0
    assert len(brief.notes.searches) == 3
    assert str(failure) in " ".join(brief.notes.assumptions).lower()


def test_different_preferred_currency_without_conversion():
    pay = normalize_salary("Base salary: USD $100,000 to $150,000 per year", "USD")
    metrics = measure([ad(salary=pay)], {}, date(2026, 12, 12), "INR")
    assert metrics.salary.disclosed == 1
    assert metrics.salary.comparable == 0
    assert metrics.salary.median is None


def test_location_preserves_requested_disambiguator():
    from scout.jobs import location_matches

    assert not location_matches("Portland, Oregon", "Portland, ME")
    assert not location_matches("Portland, OR", "Portland, Maine")
    assert location_matches("Portland, Maine", "Portland, ME")
    assert location_matches("San Francisco, CA; Portland, ME", "Portland, Maine")


@pytest.mark.parametrize(
    ("arrangement", "description"),
    [
        ("remote", "This role is not fully remote."),
        ("hybrid", "Our offices run hybrid cloud workloads."),
        ("onsite", "This role requires no on-site work."),
    ],
)
def test_arrangement_does_not_accept_incidental_or_negative_cues(arrangement, description):
    from scout.jobs import _arrangement_matches
    from scout.schemas import Request

    assert not _arrangement_matches(Request(arrangement=arrangement), "New York", description)


def test_fixed_base_salary_counts_as_disclosure():
    from scout.analysis import has_pay_disclosure

    assert has_pay_disclosure("Base salary: USD $125,000 per year.")
    assert not has_pay_disclosure("Salary is competitive. We offer a $2,000 training budget.")
