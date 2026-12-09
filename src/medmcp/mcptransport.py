"""The stdio transport to a stack, with answers the MCP SDK cannot read repaired.

The SDK parses each line a stack writes with pydantic, which refuses an integer of
more than 4300 digits (Python's limit for turning digits into an ``int``). The SDK
logs that line and drops it, so the call it answers never ends: in the chat it
turns into a background task that stays "working" for good. A stack can write such
a number without noticing (pydantic writes any ``int`` in full).

:func:`stdio_client` is the SDK's, with one step between it and the session: a
line the SDK could not read has every number too long to read turned into a string
(its digits kept) and is read again. A line that still cannot be read becomes an
error answer to the request it carries, so the call fails with a reason instead of
hanging. A result's text blocks get the same treatment (FastMCP repeats a structured
result there as JSON text, which the core reads again). Everything else passes
through untouched.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TextIO, cast

import anyio
import pydantic
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp import types
from mcp.client.stdio import StdioServerParameters
from mcp.client.stdio import stdio_client as sdk_stdio_client
from mcp.shared.message import SessionMessage

log = logging.getLogger(__name__)

#: Numbers longer than this are read as strings; Python reads at most 4300 digits.
MAX_NUMBER_CHARS = 4000
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ID = re.compile(r'"id"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+)')
_LONG_DIGITS = re.compile(rf"\d{{{MAX_NUMBER_CHARS + 1},}}")
#: JSON-RPC's code for "the server's message could not be parsed".
PARSE_ERROR = -32700


def defuse_numbers(line: str) -> str:
    """*line* with every number longer than :data:`MAX_NUMBER_CHARS` written as a string.

    Strings are copied as they are (a digit inside a string is not a number), so
    only bare JSON numbers change: ``{"v": 1000…0}`` becomes ``{"v": "1000…0"}``.
    """
    out: list[str] = []
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c == '"':
            j = i + 1
            while j < n and line[j] != '"':
                j += 2 if line[j] == "\\" else 1
            out.append(line[i : j + 1])
            i = j + 1
        elif c == "-" or c.isdigit():
            m = _NUMBER.match(line, i)
            if m is None:
                out.append(c)
                i += 1
                continue
            token = m.group(0)
            out.append(json.dumps(token) if len(token) > MAX_NUMBER_CHARS else token)
            i = m.end()
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _unread_line(exc: Exception) -> str | None:
    """The line behind a parse failure of the SDK, when the exception carries it."""
    if not isinstance(exc, pydantic.ValidationError):
        return None
    for err in exc.errors():
        if err.get("type") == "json_invalid" and isinstance(err.get("input"), str):
            return str(err["input"])
    return None


def _defuse_texts(message: SessionMessage) -> SessionMessage:
    """*message* with long numbers in its result's text blocks written as strings.

    FastMCP renders a structured result a second time as JSON text, and the core
    reads such text as JSON in several places (a job request, a workflow's
    outputs); a number Python will not read must not reach them either.
    """
    root = message.message.root
    if not isinstance(root, types.JSONRPCResponse):
        return message
    content: object = root.result.get("content")
    if not isinstance(content, list):
        return message
    for block in cast("list[object]", content):
        if isinstance(block, dict):
            text: object = cast("dict[str, object]", block).get("text")
            if isinstance(text, str) and _LONG_DIGITS.search(text):
                cast("dict[str, object]", block)["text"] = defuse_numbers(text)
    return message


def repair(item: SessionMessage | Exception) -> SessionMessage | Exception:
    """A message for the session: the item itself, its line read again, or an error answer."""
    if not isinstance(item, Exception):
        return _defuse_texts(item)
    line = _unread_line(item)
    if line is None:
        return item
    try:
        message = types.JSONRPCMessage.model_validate_json(defuse_numbers(line))
    except pydantic.ValidationError:
        pass
    else:
        log.warning("a stack's answer held a number too long to read; it is passed on as a string")
        return _defuse_texts(SessionMessage(message))
    found = _ID.search(line)
    if found is None:
        return item
    request_id: str | int = json.loads(found.group(1))
    log.warning("a stack's answer to request %r could not be read; the call fails", request_id)
    error = types.JSONRPCError(
        jsonrpc="2.0",
        id=request_id,
        error=types.ErrorData(
            code=PARSE_ERROR,
            message="MedMCP could not read the stack's answer (it is not valid JSON-RPC).",
        ),
    )
    return SessionMessage(types.JSONRPCMessage(error))


@asynccontextmanager
async def stdio_client(
    server: StdioServerParameters, errlog: TextIO = sys.stderr
) -> AsyncGenerator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ],
    None,
]:
    """The SDK's ``stdio_client``, its incoming messages passed through :func:`repair`."""
    async with sdk_stdio_client(server, errlog) as (read, write):
        send, receive = anyio.create_memory_object_stream[SessionMessage | Exception](0)

        async def pump() -> None:
            async with send:
                async for item in read:
                    await send.send(repair(item))

        async with anyio.create_task_group() as tg:
            tg.start_soon(pump)
            try:
                yield receive, write
            finally:
                tg.cancel_scope.cancel()
