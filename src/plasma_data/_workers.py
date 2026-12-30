"""Processes that work on tasks at the same time, for :func:`plasma_data.run_scan`.

Each worker is a new Python process and no fork of this one, whose OpenMP threads and MPI would not
work in a copy. It gets the function by value (cloudpickle), so a lambda or a function of a script
or a notebook works. A worker that dies takes only its own task with it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing import Pipe, connection
from typing import Any

import cloudpickle

#: how long a worker has to end after SIGTERM [s]
_PATIENCE = 5.0
#: the variables with which an MPI launcher tells a process which rank it is
_RANK = ("OMPI_COMM_", "PMIX_", "PMI_")


class Died(RuntimeError):
    """The process of a worker ended before its task did."""


def _threads() -> int:
    """Return the threads that one run in this process would use."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _environment(workers: int) -> dict[str, str]:
    """Return the environment of a worker, with its share of the threads."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(_RANK)}
    env["OMP_NUM_THREADS"] = str(max(1, _threads() // workers))
    # bound threads of every worker would be on the same first cores
    env["OMP_PROC_BIND"] = "false"
    return env


# In the worker --------------------------------------------------------------------------#


def _end_with(parent: int) -> None:
    """End this process when the one that started it is gone."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def _packed(error: Exception) -> bytes:
    """Return an error for the other process, or its text if it cannot be sent."""
    text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    if sys.version_info >= (3, 11):
        error.add_note(f"in a worker:\n{text}")
    try:
        data = cloudpickle.dumps((False, error))
        cloudpickle.loads(data)
    except Exception:  # noqa: BLE001 -- an error can hold anything
        return cloudpickle.dumps((False, RuntimeError(text)))
    return data


def serve(channel: Any) -> None:
    """Get a function, then call it with every task and send what it returns."""
    function = None
    packed = channel.recv_bytes()
    while True:
        try:
            task = channel.recv_bytes()
        except EOFError:
            return
        try:
            if function is None:
                function = cloudpickle.loads(packed)
            answer = cloudpickle.dumps((True, function(cloudpickle.loads(task))))
        except Exception as error:  # noqa: BLE001 -- raised in the other process
            answer = _packed(error)
        channel.send_bytes(answer)


def main(descriptor: int, parent: int) -> None:
    """Work until the other end of the pipe is closed."""
    # Ctrl-C reaches every process of the terminal; the parent ends its workers
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_end_with, args=(parent,), daemon=True).start()
    serve(connection.Connection(descriptor))


# In the parent --------------------------------------------------------------------------#


class _Worker:
    """One process and the pipe to it."""

    def __init__(self, function: bytes, env: dict[str, str]) -> None:
        self.channel, theirs = Pipe()
        start = (
            f"import sys; sys.path[:] = {sys.path!r}; "
            f"from plasma_data._workers import main; main({theirs.fileno()}, {os.getpid()})"
        )
        with theirs:
            self.process = subprocess.Popen(
                [sys.executable, "-c", start],
                stdin=subprocess.DEVNULL,
                pass_fds=[theirs.fileno()],
                env=env,
            )
        self.key: Any = None
        self.send(function)

    def send(self, data: bytes) -> None:
        """Send bytes; a process that is gone is noticed when its answer is read."""
        try:
            self.channel.send_bytes(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def answer(self) -> tuple[bool, Any]:
        """Return whether the task was done, and its result or its error."""
        try:
            data = self.channel.recv_bytes()
        except (EOFError, ConnectionResetError):
            code = self.process.wait()
            how = f"signal {signal.Signals(-code).name}" if code < 0 else f"code {code}"
            return False, Died(f"its process ended with {how}")
        return cloudpickle.loads(data)


class Workers:
    """Call a function with several tasks at a time, each in a process of its own.

    Parameters
    ----------
    count : int
        The most processes. They share the threads that one run here would use, and start when
        there is a task for them.
    function : callable
        ``function(task)``. It, the tasks and the results are sent between the processes.
    """

    def __init__(self, count: int, function: Callable[[Any], Any]) -> None:
        self._count = count
        self._function = cloudpickle.dumps(function)
        self._env = _environment(count)
        self._idle: list[_Worker] = []
        self._busy: dict[Any, _Worker] = {}

    @property
    def has_room(self) -> bool:
        """Whether another task would start now."""
        return len(self._busy) < self._count

    @property
    def is_working(self) -> bool:
        """Whether a task is not done yet."""
        return bool(self._busy)

    def submit(self, key: Any, task: Any) -> None:
        """Start a task; `done` returns its result with the key."""
        data = cloudpickle.dumps(task)
        worker = self._idle.pop() if self._idle else _Worker(self._function, self._env)
        worker.key = key
        self._busy[worker.channel] = worker
        worker.send(data)

    def done(self) -> list[tuple[Any, bool, Any]]:
        """Wait for a task and return those that are done: key, success, result or error."""
        found = []
        for channel in connection.wait(list(self._busy)):
            worker = self._busy.pop(channel)
            success, result = worker.answer()
            if isinstance(result, Died):
                worker.channel.close()
            else:
                self._idle.append(worker)
            found.append((worker.key, success, result))
        return found

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *_: object) -> None:
        """End every process, also one that works."""
        workers = [*self._idle, *self._busy.values()]
        self._idle, self._busy = [], {}
        for worker in workers:
            worker.process.terminate()
        for worker in workers:
            try:
                worker.process.wait(_PATIENCE)
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait()
            worker.channel.close()
