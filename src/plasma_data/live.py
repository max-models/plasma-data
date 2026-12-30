"""The live panel of a run in a terminal: how far it is, how fast it goes and how it does.

A code tells the panel how to read its :class:`State`; the panel measures the speed and the time
left and draws. It is drawn between two steps, by :meth:`LivePanel.update`, without a thread, and
only as often as someone can read it::

    def read():
        return State(sim.iteration, sim.time, end=sim.t_end, markers=sim.markers)

    with LivePanel(read, "mycode · Electrostatic") as panel:
        while sim.time < sim.t_end:
            sim.step()
            panel.update()

With MPI only one rank has a panel, and ``read`` calls nothing that waits for the others. Where
:func:`can_draw` is false (a pipe, the log of a job), write lines instead. Needs the ``live``
extra (rich).
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

__all__ = ["Check", "LivePanel", "State", "can_draw", "count", "curve", "duration"]

#: the wall time between two drawings [s]
INTERVAL = 0.5
#: the wall time between two readings, each a point of the energy curve [s]
POINTS = 0.1
#: the wall time the speed is averaged over [s]
WINDOW = 10.0
#: the most characters of the energy curve
CURVE = 48
_BLOCKS = "▁▂▃▄▅▆▇█"
#: what MPI launchers set in the environment of a rank
_RANKS = ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK")
_PREFIXES = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m", 0: ""}


@dataclass(frozen=True)
class Check:
    """A number to watch, e.g. ``Check("CFL 0.4", good=True)``.

    Attributes
    ----------
    text : str
        The name and the value.
    good : bool
        Whether the value is within its limit; else it is marked in red.
    """

    text: str
    good: bool


@dataclass(frozen=True)
class State:
    """What the panel shows of a run now; what is ``None`` is left out.

    Attributes
    ----------
    iteration : int
        The number of steps taken.
    time : float
        The simulated time [s].
    end : float, optional
        The simulated time at which the run ends [s], for the bar and the time left.
    markers : float, optional
        The number of markers.
    field_energy : float, optional
        The energy of the field, in any unit. The curve has a point for each new value.
    checks : sequence of Check, optional
        Numbers with a limit.
    finished : bool, optional
        Whether the run is over. Default: whether it has reached ``end``.
    """

    iteration: int
    time: float
    end: float | None = None
    markers: float | None = None
    field_energy: float | None = None
    checks: Sequence[Check] = ()
    finished: bool | None = None

    @property
    def share(self) -> float | None:
        """The part of the run that is done, from 0 to 1; ``None`` without an end."""
        return min(1.0, self.time / self.end) if self.end else None


def _launcher_has_terminal(process: Path = Path("/proc/self")) -> bool:
    """Return whether the output of the MPI launcher above this process is a terminal.

    Open MPI gives every rank a terminal of its own, also when ``mpirun`` writes to a file. The
    launcher is the first process above that has another output than this one. Without ``/proc``
    or on another node than the launcher it is not found, which counts as no terminal.
    """
    try:
        own = os.readlink(process / "fd/1")
        while True:
            # the name in the second field may have spaces and brackets
            parent = (process / "stat").read_text().rpartition(")")[2].split()[1]
            process = process.parent / parent
            output = os.readlink(process / "fd/1")
            if output != own:
                return output.startswith(("/dev/pts/", "/dev/tty"))
    except OSError:
        return False


def can_draw(console: Console | None = None) -> bool:
    """Return whether the output is a terminal that a panel can be redrawn on.

    Under ``mpirun`` it has to be that of ``mpirun`` too. The ranks can get different answers.

    Parameters
    ----------
    console : rich.console.Console, optional
        The console of the panel; the standard output by default.
    """
    if console is None:
        console = Console()
        if any(name in os.environ for name in _RANKS) and not _launcher_has_terminal():
            return False
    return bool(console.is_terminal and not console.is_dumb_terminal)


def count(value: float) -> str:
    """Return a number with three digits and k, M or G, e.g. ``32.8 M``."""
    for size, letter in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= size:
            return f"{value / size:.3g} {letter}"
    return f"{value:.3g}"


def duration(seconds: float) -> str:
    """Return a wall time as ``1h02m03s``."""
    minutes, seconds = divmod(int(max(seconds, 0.0)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


def curve(values: Any) -> str:
    """Return ``values`` as a line of block characters, the lowest to the highest."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2 or values.min() == values.max():
        return ""
    share = (values - values.min()) / (values.max() - values.min())
    return "".join(_BLOCKS[int(7 * one + 0.5)] for one in share)


def _seconds(value: float) -> str:
    """Return a simulated time with three digits and a prefix, e.g. ``1.5 ns``."""
    if value == 0 or not np.isfinite(value):
        return f"{value:g} s"
    power = int(3 * np.floor(np.log10(abs(value)) / 3 + 1e-9))
    if power not in _PREFIXES:
        return f"{value:.3g} s"
    return f"{value / 10.0**power:.3g} {_PREFIXES[power]}s"


class LivePanel:
    """Draw a panel below what a run prints, as a context manager.

    The last panel stays in the terminal, also after an error or Ctrl-C. It says "finished" when
    the run has reached its end (or has none) and "stopped" otherwise.

    Parameters
    ----------
    read : callable
        Returns the :class:`State` of the run now. It is called about ten times a second.
    title : str
        The title, e.g. the name of the code and of the model.
    logger : str, optional
        The name of a logger that writes to the terminal, whose lines are to go above the panel.
        What is printed goes there without it.
    console : rich.console.Console, optional
        Where to draw; the standard output by default.
    """

    def __init__(
        self,
        read: Callable[[], State],
        title: str,
        *,
        logger: str | None = None,
        console: Console | None = None,
    ) -> None:
        self._read = read
        self._title = title
        self._logger = logger
        self._console = Console() if console is None else console
        self._live: Live | None = None
        self._status = "running"
        self._start = self._drawn = self._pointed = 0.0
        #: wall time and state at the start, and of the last drawings
        self._first = (0.0, State(0, 0.0))
        self._samples: deque[tuple[float, State]] = deque()
        #: the field energy at the readings, thinned to fit
        self._energy: list[float] = []
        self._handlers: list[tuple[logging.StreamHandler, Any]] = []

    # Readings ---------------------------------------------------------------#

    def _speed(self) -> tuple[float, float]:
        """Return the steps and the simulated seconds per second of wall time."""
        (wall, first), (wall1, last) = self._samples[0], self._samples[-1]
        passed = wall1 - wall
        if passed <= 0.0:
            return 0.0, 0.0
        steps = (last.iteration - first.iteration) / passed
        return steps, (last.time - first.time) / passed

    def _sample(self, now: float, state: State) -> None:
        self._samples.append((now, state))
        while len(self._samples) > 2 and now - self._samples[1][0] > WINDOW:
            self._samples.popleft()

    def _point(self, energy: float | None) -> None:
        """Add the field energy to the curve if it is a new one."""
        if energy is None or (self._energy and self._energy[-1] == energy):
            return
        self._energy.append(energy)
        if len(self._energy) > 16 * CURVE:
            self._energy = self._energy[::2]

    # Lines ------------------------------------------------------------------#

    def _progress(self, state: State, elapsed: float, rate: float) -> list[Any]:
        """Return the bar, the share and the time left, or the time taken at the end."""
        share = state.share
        if share is None or state.end is None:
            return []
        text = duration(elapsed)
        if self._status == "running":
            left = (state.end - state.time) / rate if rate > 0.0 else None
            text = "" if left is None else f"{duration(left)} left"
        row = Table.grid(expand=True, padding=(0, 2, 0, 0))
        row.add_column(ratio=1)
        row.add_column(justify="right")
        row.add_column(justify="right")
        row.add_row(
            ProgressBar(total=1.0, completed=share), f"{100 * share:.1f} %", text
        )
        return [row]

    def render(self) -> Panel:
        """Return the panel of the last state that was read."""
        now, state = self._samples[-1]
        steps, rate = self._speed()
        at = f"t = {_seconds(state.time)}"
        if state.end:
            at += f" of {_seconds(state.end)}"
        texts = [f"step {state.iteration:,}", at]
        if steps > 0.0:
            texts.append(f"{count(steps)} steps/s")
        if state.markers is not None:
            texts.append(f"{count(state.markers)} markers")
            if steps > 0.0:
                texts.append(f"{count(state.markers * steps)} markers/s")
        lines = self._progress(state, now - self._start, rate)
        lines.append(Text("   ".join(texts)))
        checks = Text("   ").join(
            Text.assemble(
                ("✓ ", "green") if check.good else ("! ", "bold red"),
                (check.text, "" if check.good else "red"),
            )
            for check in state.checks
        )
        if checks:
            lines.append(checks)
        energy = curve(self._energy[:: 1 + len(self._energy) // CURVE])
        if energy:
            lines.append(Text.assemble("field energy  ", (energy, "magenta")))
        colour = {"running": "cyan", "finished": "green"}.get(self._status, "yellow")
        return Panel(
            Group(*lines),
            title=Text.assemble((self._title, "bold"), f" · {self._status}"),
            title_align="left",
            border_style=colour,
            width=min(100, self._console.width),
        )

    # Drawing ----------------------------------------------------------------#

    def update(self) -> None:
        """Draw the panel again if :data:`INTERVAL` has passed; call it after every step."""
        now = time.monotonic()
        if self._live is None or now - self._pointed < POINTS:
            return
        state = self._read()
        self._point(state.field_energy)
        self._pointed = now
        if now - self._drawn < INTERVAL:
            return
        self._sample(now, state)
        self._live.update(self.render(), refresh=True)
        self._drawn = time.monotonic()

    def __enter__(self) -> LivePanel:
        """Show the panel and send the log lines above it."""
        state = self._read()
        self._start = self._drawn = time.monotonic()
        self._first = (self._start, state)
        self._samples.append(self._first)
        self._point(state.field_energy)
        stdout, stderr = sys.stdout, sys.stderr
        # drawn by the steps alone: no thread reads the run while it changes
        self._live = Live(self.render(), console=self._console, auto_refresh=False)
        self._live.start(refresh=True)
        handlers = logging.getLogger(self._logger).handlers if self._logger else []
        for handler in handlers:
            stream = getattr(handler, "stream", None)
            if isinstance(handler, logging.StreamHandler) and (
                stream is stdout or stream is stderr
            ):
                self._handlers.append((handler, stream))
                handler.setStream(sys.stdout if stream is stdout else sys.stderr)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Leave the last panel in the terminal, and the log as it was."""
        if self._live is None:
            return
        try:
            state = self._read()
            reached = state.finished
            if reached is None:
                # the time is a sum of steps and may miss the end by a rounding
                reached = state.share is None or state.share > 1.0 - 1e-9
            self._status = "finished" if kind is None and reached else "stopped"
            self._point(state.field_energy)
            # the speed of the whole run
            self._samples = deque([self._first])
            self._sample(time.monotonic(), state)
            self._live.update(self.render(), refresh=True)
        finally:
            for handler, stream in self._handlers:
                handler.setStream(stream)
            self._live.stop()
            self._live = None
