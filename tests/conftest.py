import sys
import types

import pytest


class FakeWandbApiRun:
    def __init__(self, state: str):
        self.state = state
        self.summary_updates = []
        self.summary = types.SimpleNamespace(update=self.summary_updates.append)


class FakeWandbImage:
    def __init__(self, image):
        self.image = image


class FakeWandbTable:
    def __init__(self, columns, data):
        self.columns, self.data = columns, data


class FakeWandb(types.ModuleType):
    """A `wandb` module that records `init`, `log` and `finish` calls, and whose public API has
    the runs added with `add_api_run`. A continued run is at step 7 (`starting_step`), while its
    `step` is 0, as wandb 0.28.1 reported for a continued run on Daisy (2026-11-25). `Image` and
    `Table` keep their arguments."""

    NEW_RUN_ID = "new_run_id"
    CONTINUED_RUN_STEP = 7
    Image = FakeWandbImage
    Table = FakeWandbTable

    def __init__(self):
        super().__init__("wandb")
        self.init_calls, self.log_calls, self.finish_calls = [], [], []
        self.api_runs = {}

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        is_continued = kwargs["id"] is not None
        return types.SimpleNamespace(id=kwargs["id"] if is_continued else self.NEW_RUN_ID,
                                     starting_step=self.CONTINUED_RUN_STEP if is_continued else 0,
                                     step=0)

    def log(self, payload, step):
        self.log_calls.append((payload, step))

    def finish(self, exit_code=0):
        self.finish_calls.append(exit_code)

    def Api(self):
        return types.SimpleNamespace(run=lambda path: self.api_runs[path])

    def add_api_run(self, path: str, state: str) -> FakeWandbApiRun:
        run = self.api_runs[path] = FakeWandbApiRun(state)
        return run


@pytest.fixture
def fake_wandb(monkeypatch):
    """Returns a `FakeWandb` imported as `wandb`, so that no test contacts W&B."""
    wandb = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return wandb
