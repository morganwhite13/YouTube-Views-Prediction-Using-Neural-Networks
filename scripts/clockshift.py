"""Run the test suite with the clock moved, to find dates that break as time passes.

    pip install time-machine
    CLOCK_AT=2031-03-01T09:00:00Z PYTHONPATH=scripts pytest -p clockshift

Only the clock moves, not the filesystem: files written during the run keep real
timestamps, so the API's reload tests (which compare a file's age with the clock) fail
under it. Any other failure is a real time bomb.
"""

import os

_travel = None


def pytest_configure(config):
    global _travel
    when = os.environ.get("CLOCK_AT")
    if when:
        import time_machine

        _travel = time_machine.travel(when, tick=True)
        _travel.start()


def pytest_unconfigure(config):
    if _travel is not None:
        _travel.stop()
