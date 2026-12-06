"""Terminal styling for the status views: one Console, cluster chips, state colors.

Color only where it carries information — which cluster a section belongs to,
whether a host is reachable, what state a job is in. Everything is rendered as
:class:`rich.text.Text` and goes through one :class:`rich.console.Console`, so
``NO_COLOR``, a stdout that is not a terminal (``rcc ps | grep``, ``> file``)
and ``--no-color`` all produce the same plain layout: the chip brackets, the
columns and the words stay put, only the escape codes go.
"""

from __future__ import annotations

import zlib

from rich.console import Console
from rich.text import Text

_console: Console | None = None

# Chip backgrounds from the ANSI-16 set so they follow the terminal theme, each
# with a foreground that reads on both light and dark: black on the bright hues,
# white on the dark one.
CHIP_STYLES = (
    "black on cyan",
    "black on yellow",
    "black on green",
    "white on blue",
    "black on bright_magenta",
    "black on bright_blue",
)

STATE_STYLES = {"running": "green", "pending": "yellow", "cancelled": "red", "failed": "red"}


def console() -> Console:
    """The shared Console, made on first use so the environment is read then."""
    global _console
    if _console is None:
        _console = Console(soft_wrap=True)  # lines pass through uncropped and unwrapped
    return _console


def set_no_color(enabled: bool = True) -> None:
    """``--no-color``: no escape codes at all — not even the bold and dim that
    ``NO_COLOR`` (rich's convention) leaves in. Off returns to auto-detect.
    """
    global _console
    _console = Console(soft_wrap=True, color_system=None) if enabled else None


def print(text: Text | str) -> None:
    console().print(text, soft_wrap=True, highlight=False)


def chip_style(key: str) -> str:
    """One of :data:`CHIP_STYLES`, the same for a host on every run.

    ``crc32`` rather than ``hash()``: the latter is salted per process, and a
    cluster that changed color between invocations would defeat the point.
    """
    return CHIP_STYLES[zlib.crc32(key.encode("utf-8")) % len(CHIP_STYLES)]


def chip(key: str, label: str, *, width: int | None = None) -> Text:
    """``[ label ]`` with ``key``'s color behind the (padded) label.

    The brackets are literal, so in plain output the name is still set off.
    """
    padded = label.ljust(width) if width is not None else label
    text = Text("[")
    text.append(f" {padded} ", style=chip_style(key))
    text.append("]")
    return text


__all__ = ["STATE_STYLES", "chip", "chip_style", "console", "print", "set_no_color"]
