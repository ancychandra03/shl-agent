"""
Parser for SHL's real sample-conversation format (tests/traces/*.md).

These are NOT persona+facts for simulation — they're fully scripted
conversations: exact user turns, and the exact agent reply/table/
end_of_conversation SHL's own reference implementation produced. That means
we don't need an LLM to role-play a user at all: replay the literal user
turns through our /chat endpoint in order, and diff our output against the
gold reply at each turn. See replay_traces.py.

Table rows look like:
| # | Name | Test Type | Keys | Duration | Languages | URL |
|---|------|-----------|------|----------|-----------|-----|
| 1 | Java 8 (New) | K | Knowledge & Skills | 20 minutes | English (USA) | <https://...> |
"""
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GoldTurn:
    user_message: str
    agent_reply: str
    recommendations: list[dict] = field(default_factory=list)  # [{"name":..., "url":..., "test_type":...}]
    end_of_conversation: bool = False


@dataclass
class GoldTrace:
    trace_id: str
    turns: list[GoldTurn]


_TURN_SPLIT_RE = re.compile(r"^### Turn \d+\s*$", re.MULTILINE)
_TABLE_ROW_RE = re.compile(
    r"^\|\s*\d+\s*\|\s*(?P<name>[^|]+?)\s*\|\s*(?P<test_type>[^|]+?)\s*\|\s*[^|]*\|\s*[^|]*\|\s*[^|]*\|\s*<(?P<url>[^>]+)>\s*\|\s*$",
    re.MULTILINE,
)
_END_RE = re.compile(r"`end_of_conversation`:\s*\*\*(true|false)\*\*", re.IGNORECASE)


def parse_trace_file(path: str) -> GoldTrace:
    text = Path(path).read_text(encoding="utf-8")
    trace_id = Path(path).stem

    chunks = _TURN_SPLIT_RE.split(text)[1:]  # drop preamble before "### Turn 1"
    turns = []
    for chunk in chunks:
        user_match = re.search(r"\*\*User\*\*\s*\n+>\s*(.+?)(?:\n\n|\n\*\*Agent\*\*)", chunk, re.DOTALL)
        # user quote block may span multiple '>' lines
        user_block_match = re.search(r"\*\*User\*\*\s*\n+((?:>.*\n?)+)", chunk)
        if user_block_match:
            user_message = "\n".join(
                line.lstrip(">").strip() for line in user_block_match.group(1).strip().splitlines()
            ).strip()
        elif user_match:
            user_message = user_match.group(1).strip()
        else:
            continue

        agent_section_match = re.search(r"\*\*Agent\*\*\s*\n+(.*)", chunk, re.DOTALL)
        agent_section = agent_section_match.group(1) if agent_section_match else ""

        rows = []
        for m in _TABLE_ROW_RE.finditer(agent_section):
            rows.append(
                {
                    "name": m.group("name").strip(),
                    "test_type": m.group("test_type").strip(),
                    "url": m.group("url").strip(),
                }
            )

        # agent reply prose = everything before the table (or all of it, if no table)
        table_start = agent_section.find("\n| #")
        reply_prose = agent_section[: table_start if table_start != -1 else len(agent_section)]
        reply_prose = reply_prose.strip()

        end_match = _END_RE.search(chunk)
        end_of_conversation = bool(end_match and end_match.group(1).lower() == "true")

        turns.append(
            GoldTurn(
                user_message=user_message,
                agent_reply=reply_prose,
                recommendations=rows,
                end_of_conversation=end_of_conversation,
            )
        )

    return GoldTrace(trace_id=trace_id, turns=turns)


def parse_all_traces(traces_dir: str) -> list[GoldTrace]:
    return [parse_trace_file(str(p)) for p in sorted(Path(traces_dir).glob("*.md"))]


if __name__ == "__main__":
    import sys

    traces = parse_all_traces(sys.argv[1] if len(sys.argv) > 1 else "traces")
    for t in traces:
        print(f"{t.trace_id}: {len(t.turns)} turns")
        for i, turn in enumerate(t.turns, 1):
            print(f"  turn {i}: user={turn.user_message[:50]!r} recs={len(turn.recommendations)} end={turn.end_of_conversation}")
