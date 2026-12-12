from datetime import date
from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field


class Request(BaseModel):
    role: str = ""
    location: str = ""
    seniority: str = ""
    arrangement: str = ""
    currency: str = "USD"


class Question(BaseModel):
    field: Literal["role", "location"]
    prompt: str
    answer: str = ""


class Plan(BaseModel):
    titles: list[str]
    since: date
    through: date
    target: int = 12
    round: int = 0


class Pay(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["hour", "year"]


class Posting(BaseModel):
    id: str
    title: str
    employer: str
    location: str
    url: str
    published: date | None
    description: str = ""
    salary: Pay | None = None
    salary_disclosed: bool = False


class SearchResult(BaseModel):
    postings: list[Posting] = Field(default_factory=list)
    boards: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SearchLog(BaseModel):
    round: int
    title: str
    location: str
    since: date
    through: date
    boards: list[str]
    returned: int
    selection: Literal["model", "fallback"]


class ExtractedSkills(BaseModel):
    id: str
    skills: list[str] = Field(max_length=12)


class Extraction(BaseModel):
    items: list[ExtractedSkills]


class TitleChoice(BaseModel):
    index: int


class SalaryStats(BaseModel):
    disclosed: int
    comparable: int
    share: float | None
    currency: str
    median: float | None = None
    q1: float | None = None
    q3: float | None = None


class Metrics(BaseModel):
    total: int
    dated: int
    recent: int
    employers: dict[str, int]
    skills: dict[str, int]
    salary: SalaryStats


class Insight(BaseModel):
    topic: str
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings: int


class Recommendations(BaseModel):
    title: str | None
    salary_band: str | None
    skills: list[str]


class Outlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class Evidence(BaseModel):
    id: str
    title: str
    location: str
    url: str
    employer: str
    published: date | None
    skills: list[str]
    salary: Pay | None
    salary_disclosed: bool


class RunNotes(BaseModel):
    request: str
    as_of: date
    preferences: Request
    clarification: list[Question]
    postings_analyzed: int
    searches: list[SearchLog]
    assumptions: list[str]


class Brief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Outlook
    notes: RunNotes
    evidence: list[Evidence]


class ScoutState(TypedDict):
    request: str
    as_of: date
    notes: list[str]
    preferences: NotRequired[Request]
    questions: NotRequired[list[Question]]
    scope_ready: NotRequired[bool]
    plan: NotRequired[Plan]
    attempt: NotRequired[int]
    postings: NotRequired[list[Posting]]
    searches: NotRequired[list[SearchLog]]
    skills: NotRequired[dict[str, list[str]]]
    metrics: NotRequired[Metrics]
    brief: NotRequired[Brief]
