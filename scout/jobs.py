import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import unescape
from html.parser import HTMLParser

import httpx

from scout.analysis import has_pay_disclosure, normalize_salary
from scout.schemas import Pay, Plan, Posting, Request, SearchResult

BASE_URL = "https://boards-api.greenhouse.io/v1/boards"
DEFAULT_BOARDS = ("stripe", "datadog", "mongodb", "figma", "robinhood", "anthropic", "reddit", "affirm")
_STATE_NAMES = (
    """
Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|
Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|
Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|
North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|
Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming
""".replace("\n", "")
    .lower()
    .split("|")
)
_STATE_CODES = (
    "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt "
    "ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy"
).split()
STATE_NAMES = dict(zip(_STATE_CODES, _STATE_NAMES, strict=True))
_STATE_CODES_BY_NAME = {name: code for code, name in STATE_NAMES.items()}

_LOCATION_ALIASES = {
    "new york": (
        "new york",
        "new york city",
        "nyc",
        "manhattan",
        "brooklyn",
        "queens",
        "bronx",
        "staten island",
    ),
    "san francisco": ("san francisco", "san francisco bay area", "sf bay area"),
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bangalore", "bengaluru"),
}


def words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def contains(haystack: str, term: str) -> bool:
    normalized = words(term)
    return bool(normalized and f" {normalized} " in f" {words(haystack)} ")


def location_matches(location: str, requested: str) -> bool:
    city, _, qualifier = requested.partition(",")
    city, qualifier = words(city), words(qualifier)
    aliases = _LOCATION_ALIASES.get(city, (city, _STATE_CODES_BY_NAME.get(city, city)))
    if not qualifier:
        return any(contains(location, alias) for alias in aliases)
    final_location_tokens = (
        qualifier,
        STATE_NAMES.get(qualifier, qualifier),
        _STATE_CODES_BY_NAME.get(qualifier, qualifier),
    )
    return any(contains(location, f"{alias} {token}") for alias in aliases for token in final_location_tokens)


def _date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _location(row: dict) -> str:
    location = row.get("location")
    return str(location.get("name") or "") if isinstance(location, dict) else ""


def _span_matches(row: dict, request: Request, plan: Plan, query: str) -> bool:
    title, location = str(row.get("title") or ""), _location(row)
    published = _date(row.get("first_published"))
    deadline = _date(row.get("application_deadline"))
    if not (contains(title, query) and location_matches(location, request.location)):
        return False
    if deadline and deadline < plan.through:
        return False
    if published and not plan.since <= published <= plan.through:
        return False
    if not published and plan.round < 2:
        return False
    seniority = words(request.seniority)
    if seniority:
        accepted = {
            "senior": ("senior", "sr"),
            "junior": ("junior", "jr", "entry level", "early career", "new grad"),
            "entry": ("junior", "jr", "entry level", "early career", "new grad"),
            "mid": ("mid level", "intermediate"),
        }.get(seniority, (seniority,))
        if not any(contains(title, label) for label in accepted):
            return False
    return True


class _PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        if data.strip():
            self.parts.append(data.strip())

    def text(self):
        return "\n".join(self.parts)


def _dollar_currency(location: str) -> str:
    city = words(location.split(",", 1)[0])
    if city in {"toronto", "vancouver", "montreal", "ottawa", "waterloo", "calgary"}:
        return "CAD"
    if city in {"sydney", "melbourne", "brisbane"}:
        return "AUD"
    if city in {
        "new york",
        "nyc",
        "san francisco",
        "san jose",
        "seattle",
        "austin",
        "chicago",
        "boston",
        "denver",
        "los angeles",
        "atlanta",
        "washington dc",
    }:
        return "USD"
    if re.search(r",\s*(?:NY|CA|TX|WA|IL|MA|CO|GA|FL|DC|USA)\b", location):
        return "USD"
    return ""


def _structured_pay(items: list, location: str) -> Pay | None:
    if len(items) > 1:
        matching = [
            item
            for item in items
            if isinstance(item, dict) and location_matches(str(item.get("title") or ""), location)
        ]
        if not matching:
            return None
        items = matching
    candidates = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        low, high, currency = item.get("min_cents"), item.get("max_cents"), item.get("currency_type")
        if type(low) is not int or type(high) is not int or not 0 < low <= high <= 2_000_000_000:
            continue
        if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
            continue
        details = f"{item.get('title') or ''} {item.get('blurb') or ''}"
        if re.search(r"\b(?:daily|weekly|monthly|per day|per week|per month)\b", details, re.I):
            continue
        hourly = bool(re.search(r"\b(?:hourly|per hour)\b", details, re.I))
        annual = bool(re.search(r"\b(?:annual|annually|per year)\b", details, re.I))
        if (hourly and annual) or (not hourly and low < 100_000):
            continue
        period = "hour" if hourly else "year"
        candidates[(low, high, currency, period)] = Pay(
            low=low / 100,
            high=high / 100,
            currency=currency,
            period=period,
        )
    return next(iter(candidates.values())) if len(candidates) == 1 else None


_ARRANGEMENT_LABELS = {
    "remote": r"(?:fully remote|remote[- ]first|remote)",
    "hybrid": r"hybrid",
    "onsite": r"(?:on[- ]?site|in[- ]office)",
}


def _arrangement_matches(request: Request, location: str, description: str) -> bool:
    if not request.arrangement:
        return True
    label = _ARRANGEMENT_LABELS[request.arrangement]
    source_label = re.search(rf"(?<!\w){label}(?!\w)", location, re.IGNORECASE)
    positive_role_statement = re.search(
        rf"\b(?:this (?:role|position|job) (?:is|will be)|work (?:model|arrangement) *:)\s+(?:a\s+)?{label}\b",
        description,
        re.IGNORECASE,
    )
    return bool(source_label or positive_role_statement)


class Greenhouse:
    def __init__(self, client: httpx.Client, boards: tuple[str, ...] = DEFAULT_BOARDS):
        if not boards or any(not re.fullmatch(r"[a-z0-9_-]+", board) for board in boards):
            raise ValueError("Use one or more valid Greenhouse board tokens.")
        self.client = client
        self.boards = boards[:12]
        self._listings = {}
        self._details = {}

    def _get(self, path: str, params: dict | None = None) -> tuple[dict, str]:
        try:
            response = self.client.get(f"{BASE_URL}/{path}", params=params)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload, ""
            return {}, f"Greenhouse {path}: invalid response shape."
        except httpx.HTTPStatusError as exc:
            return {}, f"Greenhouse {path}: HTTP {exc.response.status_code}."
        except httpx.TimeoutException:
            return {}, f"Greenhouse {path}: timeout."
        except httpx.RequestError:
            return {}, f"Greenhouse {path}: network error."
        except ValueError:
            return {}, f"Greenhouse {path}: invalid JSON."

    def list_board(self, board: str) -> tuple[list[dict], str]:
        if board not in self._listings:
            data, warning = self._get(f"{board}/jobs")
            listings = data.get("jobs")
            if warning or not isinstance(listings, list):
                return [], warning or f"Greenhouse {board}: missing jobs array."
            self._listings[board] = [row for row in listings if isinstance(row, dict)]
        return self._listings[board], ""

    def _detail(self, board: str, row: dict, request: Request) -> tuple[Posting | None, str]:
        job_id = row.get("id")
        if not isinstance(job_id, int) or job_id < 1:
            return None, f"Greenhouse {board}: skipped job with invalid ID."
        path = f"{board}/jobs/{job_id}"
        if path not in self._details:
            data, warning = self._get(path, {"pay_transparency": "true"})
            if warning:
                return None, warning
            self._details[path] = data
        detail = self._details[path]
        location = _location(row)
        html = _PlainText()
        html.feed(unescape(str(detail.get("content") or "")))
        description = html.text()
        if not _arrangement_matches(request, location, description):
            return None, ""
        ranges = detail.get("pay_input_ranges")
        ranges = ranges if isinstance(ranges, list) else []
        salary = (
            _structured_pay(ranges, request.location)
            if ranges
            else normalize_salary(description, _dollar_currency(request.location))
        )
        url = str(row.get("absolute_url") or "")
        if not url.startswith("https://"):
            url = f"{BASE_URL}/{path}"
        return Posting(
            id=f"{board}:{row['internal_job_id'] if type(row.get('internal_job_id')) is int else job_id}",
            title=str(row["title"]).strip(),
            employer=str(row.get("company_name") or board).strip(),
            location=location,
            published=_date(row.get("first_published")),
            url=url,
            description=description,
            salary=salary,
            salary_disclosed=bool(ranges) or salary is not None or has_pay_disclosure(description),
        ), ""

    def search(self, request: Request, plan: Plan, query: str) -> SearchResult:
        result = SearchResult()
        candidates = {}
        boards = self.boards[: (3, 6, 12)[plan.round]]
        for board in boards:
            rows, warning = self.list_board(board)
            if warning:
                result.warnings.append(warning)
                continue
            result.boards.append(board)
            for row in rows:
                if not _span_matches(row, request, plan, query):
                    continue
                job_id, internal_id = row.get("id"), row.get("internal_job_id")
                if type(job_id) is not int or job_id < 1:
                    continue
                key = (board, internal_id if type(internal_id) is int else job_id)
                newest = _date(row.get("first_published")) or date.min
                previous = candidates.get(key)
                if previous is None or newest > previous[0]:
                    candidates[key] = (newest, row)
        newest_first = sorted(candidates.items(), key=lambda pair: pair[1][0], reverse=True)
        # A tool call examines at most 24 job details and reuses successful responses within the run.
        if len(newest_first) > 24:
            result.warnings.append(
                "A query matched more than 24 jobs. Only its 24 newest details were examined."
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [
                pool.submit(self._detail, board, row, request) for (board, _), (_, row) in newest_first[:24]
            ]
            for future in pending:
                post, warning = future.result()
                if warning:
                    result.warnings.append(warning)
                if post:
                    result.postings.append(post)
        return result
