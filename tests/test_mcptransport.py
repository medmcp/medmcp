"""Stack answers the MCP SDK cannot read are repaired, or fail the call instead of hanging."""

from __future__ import annotations

import json

import pydantic
from mcp import types
from mcp.shared.message import SessionMessage

from medmcp import mcptransport

HUGE = "9" * 5000


def _answer(value: str) -> str:
    result: dict[str, object] = {
        "content": [],
        "structuredContent": {"v": "VALUE"},
        "isError": False,
    }
    return json.dumps({"jsonrpc": "2.0", "id": 7, "result": result}).replace('"VALUE"', value)


def _sdk_failure(line: str) -> Exception:
    """The exception the SDK's stdio transport passes on for a line it cannot read."""
    try:
        types.JSONRPCMessage.model_validate_json(line)
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("the SDK read the line")


def test_long_numbers_become_strings_and_nothing_else_changes() -> None:
    """Only bare numbers past the limit change; digits inside strings and short ones stay."""
    line = f'{{"a": {HUGE}, "b": -{HUGE}.5e3, "c": "{HUGE}", "d": 12, "e": [1e400, -3]}}'
    out = json.loads(mcptransport.defuse_numbers(line))
    assert out["a"] == HUGE
    assert out["b"] == f"-{HUGE}.5e3"
    assert out["c"] == HUGE
    assert out["d"] == 12
    assert out["e"][1] == -3


def test_escaped_quotes_inside_strings_do_not_confuse_the_scan() -> None:
    """A string holding an escaped quote and digits is copied as it is."""
    line = f'{{"s": "say \\"{HUGE}\\"", "n": {HUGE}}}'
    out = json.loads(mcptransport.defuse_numbers(line))
    assert out["s"] == f'say "{HUGE}"'
    assert out["n"] == HUGE


def test_an_answer_with_a_huge_integer_is_read_again() -> None:
    """The SDK drops the line; the repair hands the session the answer, number as a string."""
    repaired = mcptransport.repair(_sdk_failure(_answer(HUGE)))
    assert isinstance(repaired, SessionMessage)
    root = repaired.message.root
    assert isinstance(root, types.JSONRPCResponse)
    assert root.id == 7
    assert root.result["structuredContent"] == {"v": HUGE}


def test_an_answer_that_stays_unreadable_fails_its_call() -> None:
    """A line still broken after the repair becomes an error answer to its request id."""
    broken = '{"jsonrpc": "2.0", "id": 7, "result": {"v": ' + HUGE + ", }"
    repaired = mcptransport.repair(_sdk_failure(broken))
    assert isinstance(repaired, SessionMessage)
    root = repaired.message.root
    assert isinstance(root, types.JSONRPCError)
    assert root.id == 7
    assert root.error.code == mcptransport.PARSE_ERROR


def test_everything_else_passes_through() -> None:
    """Messages, other exceptions and lines without a request id are left alone."""
    msg = SessionMessage(types.JSONRPCMessage.model_validate_json(_answer("1")))
    assert mcptransport.repair(msg) is msg
    other = RuntimeError("closed")
    assert mcptransport.repair(other) is other
    no_id = _sdk_failure('{"jsonrpc": "2.0", "method": "x", "params": {"v": ' + HUGE + ", }}")
    assert mcptransport.repair(no_id) is no_id


def test_long_numbers_in_text_blocks_become_strings() -> None:
    """The JSON text FastMCP renders beside a structured result is defused as well."""
    text = json.dumps({"kind": "huge"}).replace("}", f', "value": {HUGE}}}')
    result: dict[str, object] = {
        "content": [{"type": "text", "text": text}, {"type": "text", "text": "12 ok"}],
        "isError": False,
    }
    line = json.dumps({"jsonrpc": "2.0", "id": 3, "result": result})
    message = SessionMessage(types.JSONRPCMessage.model_validate_json(line))
    repaired = mcptransport.repair(message)
    assert isinstance(repaired, SessionMessage)
    root = repaired.message.root
    assert isinstance(root, types.JSONRPCResponse)
    blocks = root.result["content"]
    assert json.loads(blocks[0]["text"]) == {"kind": "huge", "value": HUGE}
    assert blocks[1]["text"] == "12 ok"
