import re
from collections import Counter
from datetime import date, timedelta
from statistics import median, quantiles

from scout.schemas import Metrics, Pay, Posting, SalaryStats

_CURRENCIES = {
    "USD": "USD",
    "US$": "USD",
    "CAD": "CAD",
    "CA$": "CAD",
    "GBP": "GBP",
    "£": "GBP",
    "EUR": "EUR",
    "€": "EUR",
    "INR": "INR",
    "₹": "INR",
    "AUD": "AUD",
    "A$": "AUD",
}
_CURRENCY = r"USD|US\$|CAD|CA\$|GBP|EUR|INR|AUD|A\$|[$£€₹]"
_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?(?:[kK](?!\w))?(?![\d,])"
_RANGE = re.compile(
    rf"(?P<currency>{_CURRENCY})\s*\$?\s*(?P<low>{_AMOUNT})\s*(?:[-–—]|to)\s*"
    rf"(?:(?P<end_currency>{_CURRENCY})\s*\$?\s*)?(?P<high>{_AMOUNT})",
    re.IGNORECASE,
)
_PAY_CONTEXT = re.compile(r"\b(?:salary|base pay|pay range|compensation|hourly pay|hourly rate)\b", re.I)
_HOUR = re.compile(r"(?:\b(?:per hour|hourly)\b|/\s*(?:hr|hour)\b)", re.I)
_YEAR = re.compile(r"(?:\b(?:per year|annual(?:ly)?)\b|/\s*(?:yr|year)\b)", re.I)
_OTHER_PERIOD = re.compile(
    r"(?:\b(?:per (?:day|week|month)|monthly|weekly|daily)\b|/\s*(?:day|wk|week|mo|month)\b)", re.I
)
_SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "sql": "SQL",
    "python": "Python",
    "aws": "AWS",
    "amazon web services": "AWS",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "react.js": "React",
    "react": "React",
    "golang": "Go",
    "go": "Go",
    "ci/cd": "CI/CD",
}


def _amount(text: str) -> float:
    cleaned = text.lower().replace(",", "")
    return float(cleaned.removesuffix("k")) * (1000 if cleaned.endswith("k") else 1)


def normalize_salary(text: str, dollar_currency: str) -> Pay | None:
    """Accept a single plausible, currency-specific base-pay range."""
    candidates = {}
    for match in _RANGE.finditer(text):
        before = text[max(0, match.start() - 130) : match.start()]
        after = text[match.end() : match.end() + 28]
        # Nearby figures and periods can belong to a second range.
        before = re.split(r"[;.!?\n]", before)[-1] or before.rstrip().split("\n")[-1]
        after = re.split(r"[;.!?\n]", after, maxsplit=1)[0]
        context = f"{before} {after}"
        if not (_PAY_CONTEXT.search(context) or _HOUR.search(after) or _YEAR.search(after)):
            continue
        symbol = match["currency"].upper()
        currency = _CURRENCIES.get(symbol, dollar_currency if symbol == "$" else "")
        end_symbol = (match["end_currency"] or symbol).upper()
        end_currency = _CURRENCIES.get(end_symbol, currency if end_symbol == "$" else "")
        if not currency or currency != end_currency or _OTHER_PERIOD.search(context):
            continue
        if symbol == "$" and ("CAD" in context.upper() or "AUD" in context.upper()):
            continue
        low, high = _amount(match["low"]), _amount(match["high"])
        hourly = bool(_HOUR.search(context))
        if hourly and _YEAR.search(context):
            continue
        if not (0 < low <= high < 20_000_000):
            continue
        if not hourly and low < 1000:
            continue
        period = "hour" if hourly else "year"
        candidates[(low, high, currency, period)] = Pay(low=low, high=high, currency=currency, period=period)
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def has_pay_disclosure(text: str) -> bool:
    amount = re.compile(rf"{_CURRENCY}\s*\$?\s*{_AMOUNT}", re.IGNORECASE)
    for match in amount.finditer(text):
        # Require the pay label in the same clause as the amount.
        context = re.split(r"[;.!?]", text[max(0, match.start() - 100) : match.start()])[-1]
        if _PAY_CONTEXT.search(context):
            return True
    return False


def _has_skill(text: str, skill: str) -> bool:
    # The case-sensitive Go check avoids counting the ordinary verb.
    flags = 0 if skill == "Go" else re.I
    return bool(re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text, flags))


def verified_skills(description: str, proposed: list[str]) -> list[str]:
    found = {}
    for entry in proposed:
        skill = " ".join(entry.split())
        if not 1 < len(skill) <= 50 or not skill[0].isalnum():
            continue
        canonical = _SKILL_ALIASES.get(skill.casefold(), skill)
        aliases = [alias for alias, value in _SKILL_ALIASES.items() if value == canonical]
        terms = [skill, *aliases] if canonical != "Go" else ["Go", "golang"]
        if any(_has_skill(description, term) for term in terms):
            found[canonical.casefold()] = canonical
    return sorted(found.values(), key=str.casefold)


def measure(postings: list[Posting], extraction: dict[str, list[str]], as_of: date, currency: str) -> Metrics:
    employers = Counter(post.employer for post in postings)
    skill_counts = Counter()
    skill_names = {}
    disclosed = 0
    comparable = []
    for post in postings:
        for skill in verified_skills(post.description, extraction.get(post.id, [])):
            skill_counts[skill.casefold()] += 1
            skill_names.setdefault(skill.casefold(), skill)
        pay = post.salary
        disclosed += bool(post.salary_disclosed or pay)
        if pay and pay.currency == currency:
            multiplier = 2080 if pay.period == "hour" else 1
            comparable.append((pay.low + pay.high) / 2 * multiplier)
    if len(comparable) >= 2:
        q1, _, q3 = quantiles(comparable, n=4, method="inclusive")
    else:
        q1 = q3 = None

    def by_frequency(item):
        return -item[1], item[0].casefold()

    return Metrics(
        total=len(postings),
        dated=sum(post.published is not None for post in postings),
        recent=sum(
            post.published is not None and as_of - timedelta(days=30) <= post.published <= as_of
            for post in postings
        ),
        employers=dict(sorted(employers.items(), key=by_frequency)),
        skills={skill_names[key]: count for key, count in sorted(skill_counts.items(), key=by_frequency)},
        salary=SalaryStats(
            disclosed=disclosed,
            comparable=len(comparable),
            share=round(disclosed / len(postings) * 100, 1) if postings else None,
            currency=currency,
            median=round(median(comparable), 2) if comparable else None,
            q1=round(q1, 2) if q1 is not None else None,
            q3=round(q3, 2) if q3 is not None else None,
        ),
    )
