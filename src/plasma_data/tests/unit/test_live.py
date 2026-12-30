"""The live panel of a run in a terminal."""

import io
import logging
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from rich.console import Console

from plasma_data import live
from plasma_data.live import Check, LivePanel, LiveView, State, can_draw


class Run:
    """A run of ``steps`` steps of 1 ns."""

    def __init__(self, steps: int = 20, **shown) -> None:
        self.steps, self.shown, self.iteration = steps, shown, 0

    def read(self) -> State:
        options = {"end": self.steps * 1e-9, "markers": 2000.0, **self.shown}
        energy = math.sin(self.iteration)
        return State(
            self.iteration, self.iteration * 1e-9, field_energy=energy, **options
        )

    def go(self, screen: Console, steps: int | None = None, each=None, **options):
        with LivePanel(self.read, "code · Model", console=screen, **options) as panel:
            for _ in range(self.steps if steps is None else steps):
                self.iteration += 1
                if each is not None:
                    each()
                panel.update()


def terminal(**options) -> Console:
    options = {"force_terminal": True, "width": 100, "color_system": None, **options}
    return Console(file=io.StringIO(), **options)


def last(screen: Console) -> str:
    """Return the panel that stays in the terminal."""
    text = screen.file.getvalue()
    return text[text.rindex("╭") :]


@pytest.fixture
def every_step(monkeypatch):
    """Draw at every step."""
    monkeypatch.setattr(live, "INTERVAL", 0.0)
    monkeypatch.setattr(live, "POINTS", 0.0)
    monkeypatch.setattr(live, "SHARE", math.inf)


def test_import_of_the_package_does_not_load_rich() -> None:
    code = "import sys, plasma_data; assert 'rich' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_run_from_start_to_end(every_step) -> None:
    screen = terminal()
    Run().go(screen)
    text = screen.file.getvalue()
    assert "code · Model · running" in text and " left" in text
    text = last(screen)
    assert "finished" in text and "100.0 %" in text and "left" not in text
    assert "step 20" in text and "t = 20 ns of 20 ns" in text
    assert "2 k markers" in text and "markers/s" in text and "field energy" in text


def test_it_is_drawn_only_as_often_as_it_can_be_read(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    reads, run = [], Run(100)

    def read():
        reads.append(clock[0])
        return run.read()

    screen = terminal()
    with LivePanel(read, "code", console=screen) as panel:
        for _ in range(100):  # 0.01 s each
            clock[0] += 0.01
            run.iteration += 1
            panel.update()
    assert 9 <= len(reads) <= 13  # every 0.1 s, at the start and at the end
    assert screen.file.getvalue().count("╭") <= 5


@pytest.mark.parametrize("stop", [KeyboardInterrupt, RuntimeError])
def test_an_error_gives_the_terminal_back(every_step, stop) -> None:
    screen, run = terminal(), Run()

    def raises() -> None:
        if run.iteration == 5:
            raise stop("now")

    with pytest.raises(stop):
        run.go(screen, each=raises)
    assert "stopped" in last(screen) and "step 5" in last(screen)
    text = screen.file.getvalue()
    assert text.rindex("\x1b[?25h") > text.rindex("\x1b[?25l")  # the cursor is back


def test_the_end_of_a_run() -> None:
    for steps, options, status in [
        (20, {}, "finished"),
        (7, {}, "stopped"),
        (7, {"end": None}, "finished"),
        (7, {"finished": True}, "finished"),
        (7, {"end": None, "finished": False}, "stopped"),
        (0, {}, "stopped"),
    ]:
        screen = terminal()
        Run(**options).go(screen, steps)
        assert f"· {status}" in last(screen), (steps, options)


def test_a_sum_of_time_steps_reaches_the_end() -> None:
    screen, time = terminal(), math.nextafter(1.0, 0.0)
    with LivePanel(lambda: State(10, time, end=1.0), "code", console=screen):
        pass
    assert "finished" in last(screen)


def test_a_finished_run_without_a_step() -> None:
    screen, run = terminal(), Run()
    run.iteration = 20
    run.go(screen, 0)
    text = last(screen)
    assert "finished" in text and "100.0 %" in text and "steps/s" not in text


def test_what_is_not_known_is_left_out(every_step) -> None:
    screen = terminal()
    with LivePanel(lambda: State(3, 0.0), "code", console=screen) as panel:
        panel.update()
    text = last(screen)
    assert "step 3" in text and "t = 0 s" in text
    for word in ("%", "left", "markers", "energy", "✓", "!"):
        assert word not in text


def test_checks_past_their_limit_are_marked() -> None:
    screen = terminal()
    Run(checks=[Check("CFL 0.4", True), Check("energy +9 %", False)]).go(screen)
    assert "✓ CFL 0.4   ! energy +9 %" in last(screen)


def test_a_title_is_no_markup() -> None:
    screen = terminal()
    with LivePanel(lambda: State(0, 0.0), "code [red] · [/]", console=screen):
        pass
    assert "code [red] · [/] · " in last(screen)


def test_prints_and_log_lines_go_above_the_panel(every_step, capsys) -> None:
    logger = logging.getLogger("code")
    handler, other = logging.StreamHandler(sys.stdout), logging.NullHandler()
    logger.handlers[:] = [handler, other]
    try:
        # the console of a terminal: sys.stdout
        screen = Console(force_terminal=True, width=100)
        before = handler.stream

        def each() -> None:
            assert handler.stream is not before
            print("printed")
            logger.warning("logged")

        Run().go(screen, each=each, logger="code")
        assert handler.stream is before
    finally:
        logger.handlers[:] = []
    text = capsys.readouterr().out
    assert text.count("printed") == text.count("logged") == 20
    assert max(text.rindex("printed"), text.rindex("logged")) < text.rindex("╭")


def test_the_speed_is_that_of_the_last_seconds() -> None:
    panel, iteration = LivePanel(lambda: State(0, 0.0), "code", console=terminal()), 0
    for wall in range(30):
        panel._sample(float(wall), State(iteration, 1e-9 * iteration))
        iteration += 7 if wall > 15 else 1000
    assert panel.speed() == pytest.approx((7.0, 7e-9))


def test_the_curve_has_a_point_for_each_new_value() -> None:
    panel = LivePanel(lambda: State(0, 0.0), "code", console=terminal())
    for value in (1.0, 1.0, None, 2.0, 2.0, 1.0):
        panel._see(State(0, 0.0, field_energy=value))
    assert panel._energy == [1.0, 2.0, 1.0]
    for value in range(5000):
        panel._see(State(0, 0.0, field_energy=float(value)))
    assert len(panel._energy) <= 16 * live.CURVE


class Words(LiveView):
    """A view that keeps the words of each drawing."""

    def _draw(self) -> None:
        self.drawn.append((self.state.iteration, self.status, self.left()))

    def _open(self) -> None:
        self.drawn = []
        self._draw()


def test_another_view_of_a_run(every_step) -> None:
    run = Run(4)
    view = Words(run.read, unfinished="paused")
    for steps, status in [(2, "paused"), (2, "finished")]:
        with view:
            for _ in range(steps):
                run.iteration += 1
                view.update()
        assert [status for _, status, _ in view.drawn] == ["running"] * 3 + [status]
        assert view.drawn[1][2].endswith(" left") and not view.drawn[-1][2]
    view.update()  # after the end nothing is drawn
    assert len(view.drawn) == 4


def test_slow_drawings_are_made_less_often(monkeypatch) -> None:
    clock, times = [0.0], []
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])

    class Slow(Words):
        def _draw(self) -> None:
            times.append(clock[0])
            clock[0] += 0.02

    with Slow(Run().read) as view:
        for _ in range(1000):  # steps of 10 ms
            clock[0] += 0.01
            view.update()
    gaps = np.diff(times[1:-1])  # the first cost is known after the first update
    assert len(gaps) >= 3 and (gaps >= 0.02 / live.SHARE).all()


def test_can_draw_only_on_a_terminal(monkeypatch) -> None:
    assert can_draw(terminal())
    assert not can_draw(terminal(force_terminal=False))
    monkeypatch.setenv("TERM", "dumb")
    assert not can_draw(terminal())


def process(folder, number: int, parent: int, output: str) -> None:
    """Write what ``/proc`` says of a process."""
    (folder / str(number) / "fd").mkdir(parents=True)
    (folder / str(number) / "fd/1").symlink_to(output)
    (folder / str(number) / "stat").write_text(f"{number} (a) b) S {parent} 1 1")


@pytest.mark.parametrize(
    ("output", "draws"),
    [("/dev/pts/3", True), ("/tmp/run.log", False), ("pipe:[12]", False)],
)
def test_the_output_of_the_launcher_counts(tmp_path, output, draws) -> None:
    process(tmp_path, 7, 6, "/dev/pts/9")
    process(tmp_path, 6, 5, "/dev/pts/9")  # e.g. `uv run` between mpirun and the code
    process(tmp_path, 5, 1, output)
    assert live._launcher_has_terminal(tmp_path / "7") is draws


def test_a_launcher_that_is_not_found_has_no_terminal(tmp_path) -> None:
    process(tmp_path, 7, 6, "/dev/pts/9")
    assert not live._launcher_has_terminal(tmp_path / "7")


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs mpirun")
def test_mpirun_into_a_file_draws_nothing(tmp_path) -> None:
    code = "from plasma_data.live import can_draw; print('draws', can_draw())"
    command = ["mpirun", "--oversubscribe", "-n", "2", sys.executable, "-c", code]
    with open(tmp_path / "log", "w") as log:
        subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            timeout=60,
            check=True,
            env={**os.environ, "TERM": "xterm"},
        )
    assert (tmp_path / "log").read_text().count("draws False") == 2


@pytest.mark.parametrize(
    ("value", "text"), [(3.0, "3"), (4096, "4.1 k"), (2.5e6, "2.5 M"), (1e10, "10 G")]
)
def test_counts(value: float, text: str) -> None:
    assert live.count(value) == text


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(-1, "0s"), (59.9, "59s"), (125, "2m05s"), (7384, "2h03m04s")],
)
def test_durations(seconds: float, text: str) -> None:
    assert live.duration(seconds) == text


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.0, "0 s"), (1.5e-9, "1.5 ns"), (2.0, "2 s"), (1e-20, "1e-20 s")],
)
def test_simulated_times(value: float, text: str) -> None:
    assert live._seconds(value) == text


def test_the_curve_goes_from_low_to_high() -> None:
    assert live.curve([0, 1, 2]) == "▁▅█"
    assert live.curve([1, 1]) == live.curve([np.nan, 2]) == ""
