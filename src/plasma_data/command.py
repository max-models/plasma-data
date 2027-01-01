"""What the commands of the codes share: ``sapic run case.yaml``, ``picnic run case.yaml``.

A command runs a YAML file, and its flags change any setting of the file by its place::

    mpirun -n 4 sapic run case.yaml --timing.dt "0.05 ns" --species.e-.temperature "5 eV"

:func:`split_settings` takes these flags out of the arguments, :func:`seconds` reads a time limit,
:func:`differences` says what a restart changes, :func:`stop_signals` collects the signals of a
batch system instead of dying of them, and :class:`ProgressLines` writes about the run where
:class:`plasma_data.live.LivePanel` cannot draw. Needs the ``command`` extra (PyYAML and rich).
"""

from __future__ import annotations

import contextlib
import re
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import yaml

from plasma_data.live import duration

__all__ = [
    "STOP_SIGNALS",
    "ProgressLines",
    "differences",
    "seconds",
    "setting",
    "split_settings",
    "stop_signals",
]

#: the signals that stop a run, after the step it is in: Open MPI passes on SIGUSR1
STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)
#: the longest time between two lines about a run [s]
LINE_EVERY = 60.0


def setting(text: str) -> Any:
    """Return the value of a setting as a YAML file has it.

    YAML reads ``1e-9`` as text; here it is a number.

    Parameters
    ----------
    text : str
        The value on the command line.

    Returns
    -------
    Any
        The value: a number, a text (also a number with a unit), a list or a mapping.

    Raises
    ------
    yaml.YAMLError
        If the text is not YAML.
    """
    value = yaml.safe_load(text)
    if isinstance(value, str) and value[:1] in "+-.0123456789":
        try:
            return float(value)
        except ValueError:
            pass  # a number with a unit
    return value


def split_settings(arguments: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """Take the settings of the file out of the arguments of a command.

    Parameters
    ----------
    arguments : sequence of str
        The arguments. ``--group.name VALUE`` and ``--group.name=VALUE``, with a dot in the
        name, are settings.

    Returns
    -------
    settings : dict
        The values by their dotted places in the file.
    others : list of str
        The other arguments, in order.

    Raises
    ------
    ValueError
        If a setting has no value, or one that is not YAML.

    Examples
    --------
    >>> split_settings(["case.yaml", "--timing.num_steps", "20", "--check"])
    ({'timing.num_steps': 20}, ['case.yaml', '--check'])
    """
    settings: dict[str, Any] = {}
    others: list[str] = []
    rest = iter(arguments)
    for argument in rest:
        name, equals, text = argument.partition("=")
        if not name.startswith("--") or "." not in name:
            others.append(argument)
            continue
        if not equals:
            following = next(rest, None)
            if following is None:
                raise ValueError(f"{name} needs a value")
            text = following
        try:
            settings[name[2:]] = setting(text)
        except yaml.YAMLError:
            raise ValueError(f"{name}: {text!r} is not a YAML value") from None
    return settings, others


def seconds(text: str) -> float:
    """Return a duration such as ``23h30m``, ``90m`` or ``45s`` in seconds.

    It reads what :func:`plasma_data.live.duration` writes, and is a ``type`` for argparse.

    Parameters
    ----------
    text : str
        The hours, minutes and seconds, each with its letter; any of them can be missing.

    Returns
    -------
    float
        The seconds.

    Raises
    ------
    ValueError
        If the text is something else, or no time at all.
    """
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text)
    hours, minutes, rest = match.groups() if match else (0, 0, 0)
    total = 3600 * int(hours or 0) + 60 * int(minutes or 0) + int(rest or 0)
    if not total:
        raise ValueError(f"{text!r} is not a duration such as 23h30m")
    return float(total)


def _entries(data: Any, path: str = "") -> dict[str, Any]:
    """Return the values of a file by their places in it."""
    if isinstance(data, dict) and data:
        items = [(str(key), value) for key, value in data.items()]
    elif isinstance(data, list) and any(isinstance(each, dict) for each in data):
        names = [
            str(each.get("name", each.get("particle", number)))
            if isinstance(each, dict)
            else str(number)
            for number, each in enumerate(data)
        ]
        if len(set(names)) < len(names):
            names = [str(number) for number in range(len(data))]
        items = list(zip(names, data, strict=True))
    else:
        return {path: data}
    entries: dict[str, Any] = {}
    for key, value in items:
        entries |= _entries(value, f"{path}.{key}" if path else key)
    return entries


_MISSING = object()


def differences(before: Any, after: Any) -> list[str]:
    """Return a line for each setting that is not the same in two files.

    Parameters
    ----------
    before, after : Any
        What the two YAML files hold.

    Returns
    -------
    list of str
        Lines such as ``timing.num_steps: 20 -> 50``. An entry of a list goes by its ``name`` or
        ``particle`` if these differ, else by its number.
    """
    old, new = _entries(before), _entries(after)
    return [
        f"{name}: {old.get(name, '(not given)')} -> {new.get(name, '(not given)')}"
        for name in dict.fromkeys([*old, *new])
        if old.get(name, _MISSING) != new.get(name, _MISSING)
    ]


@contextlib.contextmanager
def stop_signals() -> Iterator[list[int]]:
    """Collect the signals that ask for a stop, :data:`STOP_SIGNALS`, instead of dying of them.

    Yields
    ------
    list of int
        The signals that came so far; look at it between two steps.
    """
    received: list[int] = []
    before = {
        each: signal.signal(each, lambda number, _: received.append(number))
        for each in STOP_SIGNALS
    }
    try:
        yield received
    finally:
        for each, handler in before.items():
            signal.signal(each, handler)


def _same(value: bool) -> bool:
    """Return what the only rank says."""
    return value


class ProgressLines:
    """The lines about a run: at each tenth of it, and at least once a minute.

    Parameters
    ----------
    step : int
        The step at which the run starts; not 0 after a restart.
    num_steps : int
        The step at which it ends.
    markers : callable
        Returns the number of markers, or None on a rank that prints nothing. All ranks call it,
        and only when a line is due.
    any_rank : callable, optional
        Returns whether its argument is true on any rank, as the clocks of the ranks differ.
        Default: for a run on one rank.

    Examples
    --------
    >>> lines = ProgressLines(0, 2, markers=lambda: 1000)
    >>> lines.update(1, 1e-9)  # doctest: +SKIP
    step 1 of 2, 1e-09 s, 1000 markers, 0.02 s per step, 0s left
    """

    def __init__(
        self,
        step: int,
        num_steps: int,
        markers: Callable[[], float | None],
        any_rank: Callable[[bool], bool] = _same,
    ) -> None:
        self._num_steps = num_steps
        self._markers, self._any_rank = markers, any_rank
        self._tenth = max(num_steps // 10, 1)
        self._printed = time.monotonic(), step

    def update(self, step: int, simulated: float) -> None:
        """Print a line if it is time for one; every rank calls it after each step.

        Parameters
        ----------
        step : int
            The number of steps so far.
        simulated : float
            The time in the simulation [s].
        """
        before, last = self._printed
        elapsed = time.monotonic() - before
        if not self._any_rank(elapsed >= LINE_EVERY or step % self._tenth == 0):
            return
        self._printed = time.monotonic(), step
        markers = self._markers()
        if markers is None or step == last:
            return
        per_step = elapsed / (step - last)
        print(
            f"step {step} of {self._num_steps}, {simulated:.4g} s, {markers:.0f} markers, "
            f"{per_step:.3g} s per step, {duration(per_step * (self._num_steps - step))} left",
            flush=True,
        )
