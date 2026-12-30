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

:class:`LiveView` is the part without the terminal: a subclass draws somewhere else, as the card
of picnic does in a notebook.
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
from typing import TYPE_CHECKING, Any

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "Check",
    "LivePanel",
    "LiveView",
    "State",
    "can_draw",
    "count",
    "curve",
    "duration",
]

#: the wall time between two drawings [s]
INTERVAL = 0.5
#: the largest share of the run's time that goes into the drawings
SHARE = 0.01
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


class LiveView:
    """Follow a run from its steps, as a context manager; a subclass draws it.

    The subclass has ``_open`` (the first drawing), ``_draw`` (the next ones, in its place) and
    ``_close``, which leaves the last one. They find the last state in ``state``, and what the
    run is doing in ``status``: "running", "finished", ``unfinished`` or, after an error or
    Ctrl-C, "stopped".

    Parameters
    ----------
    read : callable
        Returns the :class:`State` of the run now. It is called about ten times a second.
    unfinished : str, optional
        The status of a run that was left before its end, without an error.
    """

    def __init__(
        self, read: Callable[[], State], *, unfinished: str = "stopped"
    ) -> None:
        self._read = read
        self._unfinished = unfinished
        self._shown = False
        self._start = self._drawn = self._seen = self._cost = 0.0
        #: wall time and state at the start, and of the last drawings
        self._first = (0.0, State(0, 0.0))
        self._samples: deque[tuple[float, State]] = deque([self._first])
        self.status = "running"

    # For the subclasses -----------------------------------------------------#

    def _open(self) -> None:
        """Make the first drawing."""
        raise NotImplementedError

    def _draw(self) -> None:
        """Draw the state now in the place of the last drawing."""
        raise NotImplementedError

    def _close(self) -> None:
        """Leave the last drawing."""

    def _see(self, state: State) -> None:
        """Take note of a state that was read, also of those that are not drawn."""

    # Readings ---------------------------------------------------------------#

    @property
    def state(self) -> State:
        """The state of the last drawing."""
        return self._samples[-1][1]

    @property
    def elapsed(self) -> float:
        """The wall time from the start to the last drawing [s]."""
        return self._samples[-1][0] - self._start

    def speed(self) -> tuple[float, float]:
        """Return the steps and the simulated seconds per second of wall time.

        They are those of the last seconds, and at the end those of the whole run.
        """
        (wall, first), (wall1, last) = self._samples[0], self._samples[-1]
        passed = wall1 - wall
        if passed <= 0.0:
            return 0.0, 0.0
        steps = (last.iteration - first.iteration) / passed
        return steps, (last.time - first.time) / passed

    def left(self) -> str:
        """Return the time left, e.g. ``2m05s left``; empty if it is not known."""
        state, rate = self.state, self.speed()[1]
        if self.status != "running" or not state.end or rate <= 0.0:
            return ""
        return f"{duration((state.end - state.time) / rate)} left"

    def _sample(self, now: float, state: State) -> None:
        self._samples.append((now, state))
        while len(self._samples) > 2 and now - self._samples[1][0] > WINDOW:
            self._samples.popleft()

    # The run ----------------------------------------------------------------#

    def update(self) -> None:
        """Draw again if it is time; call it after every step."""
        now = time.monotonic()
        if not self._shown or now - self._seen < POINTS:
            return
        state = self._read()
        self._see(state)
        self._seen = now
        # a drawing that takes long is made less often
        if now - self._drawn < max(INTERVAL, self._cost / SHARE):
            return
        self._sample(now, state)
        self._draw()
        self._drawn = time.monotonic()
        self._cost = self._drawn - now

    def __enter__(self) -> Self:
        """Show the state before the run."""
        self.status = "running"
        state = self._read()
        self._start = self._drawn = time.monotonic()
        self._first = (self._start, state)
        self._samples = deque([self._first])
        self._see(state)
        self._open()
        self._shown = True
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Leave the last state."""
        if not self._shown:
            return
        self._shown = False
        try:
            state = self._read()
            reached = state.finished
            if reached is None:
                # the time is a sum of steps and may miss the end by a rounding
                reached = state.share is None or state.share > 1.0 - 1e-9
            done = "finished" if reached else self._unfinished
            self.status = done if kind is None else "stopped"
            self._see(state)
            # the speed of the whole run
            self._samples = deque([self._first])
            self._sample(time.monotonic(), state)
            self._draw()
        finally:
            self._close()


class LivePanel(LiveView):
    """Draw a panel below what a run prints, as a context manager.

    The last panel stays in the terminal, also after an error or Ctrl-C. It says "finished" when
    the run has reached its end (or has none).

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
    unfinished : str, optional
        The word for a run that was left before its end, without an error.
    """

    def __init__(
        self,
        read: Callable[[], State],
        title: str,
        *,
        logger: str | None = None,
        console: Console | None = None,
        unfinished: str = "stopped",
    ) -> None:
        super().__init__(read, unfinished=unfinished)
        self._title = title
        self._logger = logger
        self._console = Console() if console is None else console
        self._live: Live | None = None
        #: the field energy at the readings, thinned to fit
        self._energy: list[float] = []
        self._handlers: list[tuple[logging.StreamHandler, Any]] = []

    def _see(self, state: State) -> None:
        """Add the field energy to the curve if it is a new one."""
        energy = state.field_energy
        if energy is None or (self._energy and self._energy[-1] == energy):
            return
        self._energy.append(energy)
        if len(self._energy) > 16 * CURVE:
            self._energy = self._energy[::2]

    # Lines ------------------------------------------------------------------#

    def _progress(self) -> list[Any]:
        """Return the bar, the share and the time left, or the time taken at the end."""
        share = self.state.share
        if share is None:
            return []
        text = self.left()
        if not text and self.status != "running":
            text = duration(self.elapsed)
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
        state, (steps, _) = self.state, self.speed()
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
        lines = self._progress()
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
        colour = {"running": "cyan", "finished": "green"}.get(self.status, "yellow")
        return Panel(
            Group(*lines),
            title=Text.assemble((self._title, "bold"), f" · {self.status}"),
            title_align="left",
            border_style=colour,
            width=min(100, self._console.width),
        )

    # Drawing ----------------------------------------------------------------#

    def _open(self) -> None:
        """Show the panel and send the log lines above it."""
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

    def _draw(self) -> None:
        if self._live is not None:
            self._live.update(self.render(), refresh=True)

    def _close(self) -> None:
        """Leave the last panel in the terminal, and the log as it was."""
        for handler, stream in self._handlers:
            handler.setStream(stream)
        self._handlers = []
        if self._live is not None:
            self._live.stop()
            self._live = None
