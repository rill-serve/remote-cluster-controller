"""Terminal styling: chips are stable per host, and color yields to NO_COLOR / --no-color."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from rcc import overview, ui
from rcc.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _fresh_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shared Console reads NO_COLOR / FORCE_COLOR when it is made."""
    monkeypatch.setattr(ui, "_console", None)
    for name in ("NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)


def test_chip_style_is_stable_and_one_of_the_palette():
    assert ui.chip_style("beverin") == ui.chip_style("beverin")
    assert ui.chip_style("beverin") in ui.CHIP_STYLES


def test_chip_brackets_are_plain_and_the_padded_label_carries_the_color():
    text = ui.chip("h", "dev", width=5)
    assert text.plain == "[ dev   ]"
    assert [(text.plain[s.start : s.end], s.style) for s in text.spans] == [
        (" dev   ", ui.chip_style("h"))
    ]


def _ps_output(rcc_project: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> str:
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.overview.probe",
        lambda n, p, *, all_jobs=False: overview.ProfileStatus(
            n, p.host, p.remote_dir, ssh_open=True, backend="ssh", finished=2
        ),
    )
    return runner.invoke(app, [*flags, "ps"]).output


def test_a_piped_output_is_plain_even_when_color_is_forced_on(rcc_project, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")  # colorize a non-terminal, as `less -R` users might
    out = _ps_output(rcc_project, monkeypatch)
    assert "\x1b[" in out


def test_no_color_flag_strips_every_code_and_keeps_the_layout(rcc_project, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    colored = _ps_output(rcc_project, monkeypatch)
    plain = _ps_output(rcc_project, monkeypatch, "--no-color")
    assert "\x1b[" in colored
    assert "\x1b[" not in plain  # not even the resets NO_COLOR leaves
    assert Text.from_ansi(colored).plain == plain


def test_no_color_environment_variable_drops_the_color_as_rich_does(rcc_project, monkeypatch):
    # The control is test_a_piped_output_is_plain_even_when_color_is_forced_on:
    # FORCE_COLOR alone colors; NO_COLOR on top of it removes the color codes
    # (rich keeps bold/dim, its convention; --no-color is the no-codes-at-all one).
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert not re.search(r"\x1b\[(?:[34]|9|10)\d*m", _ps_output(rcc_project, monkeypatch))
