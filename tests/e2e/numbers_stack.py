"""A one-tool stack whose results are numbers JSON cannot carry plainly.

Used by ``tests/e2e/large_numbers.py``. ``measure`` returns, by ``kind``:
``inf`` and ``overflow`` (positive infinity; pydantic writes ``Infinity``),
``nan`` (``NaN``), and ``huge`` (an integer of 5000 digits, beyond what Python
reads back from JSON by default).
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp: FastMCP = FastMCP("numbers-stack")


@mcp.tool()
def measure(kind: str) -> dict[str, object]:
    """Return a measurement of the given kind."""
    values: dict[str, object] = {
        "inf": float("inf"),
        "nan": float("nan"),
        "overflow": 1e308 * 10,
        "huge": 10**4999,
    }
    return {"kind": kind, "value": values.get(kind, 0)}


if __name__ == "__main__":
    mcp.run()
