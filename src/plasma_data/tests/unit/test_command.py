"""What the commands of the codes share."""

import os
import signal

import pytest

from plasma_data import command
from plasma_data.live import duration


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("20", 20),
        ("1e-9", 1e-9),
        ("-.5", -0.5),
        ("0.05 ns", "0.05 ns"),
        ("[potential, density]", ["potential", "density"]),
        ("{name: Explicit}", {"name": "Explicit"}),
        ("true", True),
    ],
)
def test_a_value_is_read_as_in_a_file(text, value):
    assert command.setting(text) == value


def test_settings_are_told_from_options():
    settings, others = command.split_settings(
        ["a.b.yaml", "--timing.dt", "-1e-9", "--output", "x.y", "--a.b=c=d", "--check"]
    )
    assert settings == {"timing.dt": -1e-9, "a.b": "c=d"}
    assert others == ["a.b.yaml", "--output", "x.y", "--check"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [(["--a.b"], "--a.b needs a value"), (["--a.b", "[1"], "is not a YAML value")],
)
def test_a_wrong_setting_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        command.split_settings(arguments)


@pytest.mark.parametrize(
    ("text", "value"), [("23h30m", 84600), ("90m", 5400), ("45s", 45), ("1h5s", 3605)]
)
def test_a_duration(text, value):
    assert command.seconds(text) == value


@pytest.mark.parametrize("text", ["", "0s", "5", "1.5h", "30m2h", "soon"])
def test_what_is_no_duration(text):
    with pytest.raises(ValueError, match="not a duration"):
        command.seconds(text)


@pytest.mark.parametrize("value", [7, 61, 5025, 90000])
def test_a_written_duration_can_be_read(value):
    assert command.seconds(duration(value)) == value


def test_the_differences_of_two_files():
    before = {"timing": {"dt": 1}, "species": [{"name": "e-", "t": 1}, {"name": "p"}]}
    after = {"timing": {"dt": 2}, "species": [{"name": "p"}, {"name": "e-", "t": 3}]}
    assert command.differences(before, after) == [
        "timing.dt: 1 -> 2",
        "species.e-.t: 1 -> 3",
    ]
    assert command.differences(before, before) == []
    # the same name twice: by number
    twice = [{"name": "a", "b": 1}, {"name": "a", "b": 2}]
    assert command.differences(twice, twice[::-1]) == ["0.b: 1 -> 2", "1.b: 2 -> 1"]


def test_a_setting_that_becomes_empty_is_a_difference():
    assert command.differences({}, {"a": {"b": None}}) == [
        ": {} -> (not given)",
        "a.b: (not given) -> None",
    ]


@pytest.mark.parametrize("number", command.STOP_SIGNALS)
def test_signals_are_collected_and_then_given_back(number):
    before = signal.getsignal(number)
    with command.stop_signals() as received:
        assert received == []
        os.kill(os.getpid(), number)
        assert received == [number]
    assert signal.getsignal(number) is before


class Clock:
    """A clock that goes on by hand."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(command.time, "monotonic", lambda: self.now)


def test_a_line_at_each_tenth(monkeypatch, capsys):
    clock = Clock(monkeypatch)
    lines = command.ProgressLines(0, 20, markers=lambda: 1500.0)
    for step in range(1, 5):
        clock.now += 0.5
        lines.update(step, step * 1e-9)
    assert capsys.readouterr().out.splitlines() == [
        "step 2 of 20, 2e-09 s, 1500 markers, 0.5 s per step, 9s left",
        "step 4 of 20, 4e-09 s, 1500 markers, 0.5 s per step, 8s left",
    ]


def test_a_line_after_a_minute(monkeypatch, capsys):
    clock = Clock(monkeypatch)
    lines = command.ProgressLines(100, 1000, markers=lambda: 1)
    clock.now = 61.0
    lines.update(101, 0.0)
    assert "step 101 of 1000" in capsys.readouterr().out


def test_every_rank_counts_when_one_clock_is_late(monkeypatch, capsys):
    Clock(monkeypatch)
    asked = []
    lines = command.ProgressLines(
        0, 1000, markers=lambda: asked.append(1), any_rank=lambda late: True
    )
    lines.update(1, 0.0)
    assert asked == [1]  # and it prints nothing, as it is not rank 0
    assert capsys.readouterr().out == ""
