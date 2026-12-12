import argparse
import os
import re
import sys
from datetime import date
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.types import Command
from ollama import ResponseError
from pydantic import BaseModel

from scout.agent import build_graph
from scout.brief import render_markdown, save_brief
from scout.jobs import DEFAULT_BOARDS, Greenhouse
from scout.schemas import Request

DEFAULT_MODEL = "qwen3:4b-instruct"


class _ConnectionCheck(BaseModel):
    status: str


@tool
def confirm_connection(status: str) -> str:
    """Confirm the model can call a tool."""
    return status


def _check(model, source: Greenhouse) -> int:
    rows, warning = source.list_board(source.boards[0])
    if warning:
        print(warning, file=sys.stderr)
    else:
        print(f"Greenhouse: {source.boards[0]} responded with {len(rows)} open listing(s).")
    try:
        probe = model.with_structured_output(_ConnectionCheck, method="json_schema")
        status = _ConnectionCheck.model_validate(probe.invoke("Set the status field to OK.")).status
        if status.strip().upper() != "OK":
            raise ValueError("Unexpected structured status.")
        call = model.bind_tools([confirm_connection]).invoke(
            "Call confirm_connection with status OK. Use the tool call instead of a text answer."
        )
        if not any(item["name"] == confirm_connection.name for item in call.tool_calls):
            raise ValueError("Model did not return a native tool call.")
    except (httpx.HTTPError, OutputParserException, OSError, ResponseError, ValueError) as error:
        print(
            f"Ollama check failed ({type(error).__name__}). Check the server and model name.", file=sys.stderr
        )
        return 1
    print(f"Ollama: {model.model} returned validated structured output and a native tool call.")
    return int(bool(warning))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build an evidence-backed talent market brief from live postings."
    )
    parser.add_argument("request", nargs="?", help='Use "Role, City[, State]" or "Role in City".')
    parser.add_argument("--seniority", default="", help="A title level such as senior, junior or intern.")
    parser.add_argument("--arrangement", choices=["onsite", "remote", "hybrid"], default="")
    parser.add_argument(
        "--currency", default="USD", help="Three-letter salary reporting currency. No FX conversion."
    )
    parser.add_argument(
        "--output", type=Path, default=Path(".scout-run"), help="Directory for brief.json and brief.md."
    )
    parser.add_argument(
        "--check", action="store_true", help="Check the jobs API and structured model connection."
    )
    args = parser.parse_args()
    currency = args.currency.strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", currency):
        parser.error("--currency must be a three-letter currency code, such as USD.")
    if not args.check and not args.request:
        parser.error("Provide a role and location or use --check.")

    load_dotenv(Path.cwd() / ".env")
    board_names = os.getenv("GREENHOUSE_BOARDS", ",".join(DEFAULT_BOARDS))
    try:
        model = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", DEFAULT_MODEL),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            num_ctx=8192,
            num_predict=1200,
            client_kwargs={"timeout": 120},
        )
        with httpx.Client(timeout=httpx.Timeout(12, connect=5)) as client:
            boards = tuple(dict.fromkeys(board.strip() for board in board_names.split(",") if board.strip()))
            source = Greenhouse(client, boards)
            if args.check:
                return _check(model, source)

            graph = build_graph(model, source.search)
            config = {"configurable": {"thread_id": str(uuid4())}}
            result = graph.invoke(
                {
                    "request": args.request,
                    "as_of": date.today(),
                    "notes": [],
                    "preferences": Request(
                        seniority=args.seniority, arrangement=args.arrangement, currency=currency
                    ),
                },
                config,
            )
            if pauses := result.get("__interrupt__"):
                answers = {q["field"]: input(f"{q['prompt']} ") for q in pauses[0].value}
                result = graph.invoke(Command(resume=answers), config)
            brief = result["brief"]
            save_brief(brief, args.output)
            print(render_markdown(brief))
            print(f"Saved brief.json and brief.md to {args.output.resolve()}", file=sys.stderr)
    except (ValueError, OSError, EOFError) as error:
        print(f"Scout stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Scout canceled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
