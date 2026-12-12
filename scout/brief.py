from pathlib import Path

from scout.schemas import Brief, Evidence, Insight, Outlook, Recommendations, RunNotes, ScoutState


def confidence(support: int, coverage: float = 1):
    if support >= 20 and coverage >= 0.75:
        return "High"
    if support >= 8 and coverage >= 0.4:
        return "Medium"
    return "Low"


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _series(counts: dict[str, int], limit: int = 5) -> str:
    return ", ".join(f"{key} ({value})" for key, value in list(counts.items())[:limit])


def compose(state: ScoutState) -> Brief:
    preferences, metrics = state["preferences"], state["metrics"]
    role = preferences.role or "Unspecified role"
    location = preferences.location or "Unspecified market"
    salary = metrics.salary
    total = metrics.total
    title = state["plan"].titles[0] if total else None
    skills = list(metrics.skills)[:5]
    notes = list(dict.fromkeys(state["notes"]))
    searched = state.get("searches", [])
    if total and total < state["plan"].target:
        notes.append(
            "The sample stayed below the 12-posting target after broadening. Treat it as directional."
        )
    if searched and not total:
        notes.append(
            "The selected boards produced no usable postings for this search. This does not establish zero market demand."
        )
    notes.extend(
        [
            "Volume covers unique listings on selected Greenhouse job boards. It is not a census of open jobs or candidate supply.",
            "Recency uses the source's first publication date. Undated matches are eligible only in the final round.",
            "Compensation uses posted ranges and their midpoints. Hourly pay is annualized at 2,080 hours. No FX or compensation forecasts.",
            "Skill counts use verified mentions from a 2,000-character qualifications excerpt, or the opening excerpt if no qualifications heading was found.",
        ]
    )
    if preferences.arrangement or preferences.seniority:
        notes.append(
            "Seniority is matched by title labels. Work arrangement requires an explicit indicator in the source listing."
        )

    demand = f"{total} distinct relevant posting(s) in the selected boards."
    if total:
        demand += (
            f" {metrics.recent} of {metrics.dated} with known publication dates appeared in the last 30 days."
        )
        demand += f" Top employers: {_series(metrics.employers, 3)}."
    disclosure = f"{salary.disclosed} of {total} posting(s) disclosed detectable pay"
    if salary.share is not None:
        disclosure += f" ({salary.share:g}%)"
    disclosure += f". {salary.comparable} range(s) were usable in {salary.currency} per year."
    if salary.median is not None:
        disclosure += f" Median midpoint: {_money(salary.median, salary.currency)}."
    if salary.q1 is not None and salary.q3 is not None:
        disclosure += f" Middle 50% of midpoints: {_money(salary.q1, salary.currency)}–{_money(salary.q3, salary.currency)}."
    else:
        disclosure += " The middle 50% is unavailable with fewer than two comparable ranges."

    skill_support = len({post.id for post in state.get("postings", []) if state["skills"].get(post.id)})
    skill_finding = (
        f"Most frequent verified skills: {_series(metrics.skills)}."
        if skills
        else "No skill mentions were verified."
    )
    band = None
    if salary.comparable >= 3 and salary.q1 is not None and salary.q3 is not None:
        band = f"{_money(salary.q1, salary.currency)}–{_money(salary.q3, salary.currency)} per year"
    if total >= 20 and len(metrics.employers) >= 4 and metrics.recent >= 10:
        outlook = Outlook(
            rating="Hard to fill",
            reason="Multiple boards show recent competing demand. Candidate supply and time-to-hire remain unobserved.",
        )
    else:
        outlook = Outlook(
            rating="Competitive",
            reason="A provisional planning baseline. The observed openings alone cannot establish candidate supply or hiring difficulty.",
        )
    if not total:
        summary = f"No usable postings were analyzed for {role} in {location}. The available evidence cannot support a salary or skills recommendation."
    else:
        summary = (
            f"The selected Greenhouse boards yielded {total} distinct {role} posting(s) for {location}. "
            f"{salary.comparable} supplied comparable {salary.currency} pay ranges, and {skill_support} contained verified skills in the analyzed excerpts."
        )
    return Brief(
        role=role,
        location=location,
        summary=summary,
        insights=[
            Insight(
                topic="Demand and volume",
                finding=demand,
                postings=total,
                confidence=confidence(total, metrics.dated / total if total else 0),
            ),
            Insight(
                topic="Compensation",
                finding=disclosure,
                postings=salary.comparable,
                confidence=confidence(salary.comparable, salary.comparable / total if total else 0),
            ),
            Insight(
                topic="Skills",
                finding=skill_finding,
                postings=skill_support,
                confidence=confidence(skill_support, skill_support / total if total else 0),
            ),
        ],
        recommendations=Recommendations(title=title, salary_band=band, skills=skills),
        outlook=outlook,
        notes=RunNotes(
            request=state["request"],
            as_of=state["as_of"],
            preferences=preferences,
            clarification=state["questions"],
            postings_analyzed=total,
            searches=searched,
            assumptions=notes,
        ),
        evidence=[
            Evidence(
                id=post.id,
                title=post.title,
                location=post.location,
                url=post.url,
                employer=post.employer,
                published=post.published,
                skills=state["skills"].get(post.id, []),
                salary=post.salary,
                salary_disclosed=bool(post.salary_disclosed or post.salary),
            )
            for post in state.get("postings", [])
        ],
    )


def render_markdown(brief: Brief) -> str:
    rec, notes = brief.recommendations, brief.notes
    lines = [
        f"# Talent market brief — {brief.role}, {brief.location}",
        "",
        brief.summary,
        "",
        "## Insights",
        "",
        *[
            f"- **{item.topic} · {item.confidence} confidence · {item.postings} supporting postings.** {item.finding}"
            for item in brief.insights
        ],
        "",
        "## Recommendations",
        "",
        f"- Suggested title — {rec.title or 'Insufficient evidence'}",
        f"- Suggested salary band — {rec.salary_band or 'Insufficient evidence'}",
        f"- Lead skills — {', '.join(rec.skills) if rec.skills else 'Insufficient evidence'}",
        "",
        "## Hiring outlook",
        "",
        f"**{brief.outlook.rating}.** {brief.outlook.reason}",
        "",
        "## Run notes",
        "",
        f"- Request — {notes.request}",
        f"- Run date — {notes.as_of}",
        f"- Postings analyzed — {notes.postings_analyzed}",
        f"- Observed preferences — {notes.preferences.seniority or 'any seniority'}, "
        f"{notes.preferences.arrangement or 'any arrangement'}, {notes.preferences.currency}",
    ]
    if notes.clarification:
        lines.extend(["", "### Clarification", ""])
        lines.extend(f"- {q.prompt} **Answer:** {q.answer or '(blank)'}" for q in notes.clarification)
    else:
        lines.append("- Clarification — None needed.")
    if notes.searches:
        lines.extend(["", "### Search activity", ""])
        for log in notes.searches:
            boards = ", ".join(log.boards) or "no boards responded"
            lines.append(
                f"- Round {log.round} ({log.selection}) — {log.title}, {log.location}, "
                f"{log.since} through {log.through}. {log.returned} result(s) from {boards}."
            )
    lines.extend(["", "### Assumptions and limits", ""])
    lines.extend(f"- {note}" for note in notes.assumptions)
    lines.extend(["", "## Source postings", ""])
    for item in brief.evidence:
        line = f"- {item.title} · {item.employer} · {item.location} · {item.published or 'date unavailable'} · {item.id} · <{item.url}>"
        if item.skills:
            line += f" · Skills: {', '.join(item.skills)}"
        if item.salary:
            pay = item.salary
            line += f" · Posted pay: {_money(pay.low, pay.currency)}–{_money(pay.high, pay.currency)} per {pay.period}"
        elif item.salary_disclosed:
            line += " · Pay disclosed, range not comparable"
        lines.append(line)
    if not brief.evidence:
        lines.append("No source postings.")
    return "\n".join(lines) + "\n"


def save_brief(brief: Brief, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (directory / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
