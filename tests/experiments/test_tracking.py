import numpy as np
import PIL.Image as pimg
import pytest

from vidlu.experiments.tracking import (
    WANDB_RUN_ID_FILE_NAME,
    WandbTracker,
    flatten_scalars,
    get_wandb_run_id_path,
    get_wandb_run_path,
    to_summary_items,
    update_wandb_run_summary,
)


class TestFlattenScalars:
    def test_scalars_kept(self):
        assert flatten_scalars(dict(a=1, b=2.5, c=True)) == dict(a=1, b=2.5, c=True)

    def test_numpy_scalars_converted(self):
        result = flatten_scalars(dict(f=np.float64(0.5), i=np.int32(3), z=np.array(2.0)))
        assert result == dict(f=0.5, i=3, z=2.0)
        assert all(isinstance(v, (int, float)) for v in result.values())

    def test_nested_dicts_flattened_to_dotted_keys(self):
        result = flatten_scalars(dict(A=dict(P=0.1, R=dict(x=0.2)), b=3))
        assert result == {"A.P": 0.1, "A.R.x": 0.2, "b": 3}

    def test_non_scalars_dropped(self):
        result = flatten_scalars(dict(cm=np.eye(2), v=np.arange(3), s="text", a=1))
        assert result == dict(a=1)

    def test_per_attribute_dict_flattened(self):
        # Per-attribute metrics arrive as {metric: {attr_name: scalar}} and must
        # be flattened to dotted keys so each attribute becomes its own series.
        result = flatten_scalars({"mF1": {"sidewalk": 0.7, "surface": 0.8}, "amF1": 0.75})
        assert result == {"mF1.sidewalk": 0.7, "mF1.surface": 0.8, "amF1": 0.75}


@pytest.fixture
def new_run_tracker(fake_wandb, tmp_path):
    """Returns a `WandbTracker` of a new run on `fake_wandb`, at step 0."""
    return WandbTracker(get_wandb_run_id_path(tmp_path), resume=None)


def test_wandb_tracker_step_clamp(new_run_tracker):
    assert new_run_tracker._clamp_step(5) == 5
    assert new_run_tracker._clamp_step(3) == 5  # non-monotonic input clamped
    assert new_run_tracker._clamp_step(7) == 7


class TestWandbTrackerLogTable:
    def test_rows_become_a_table_under_the_split_prefixed_name(self, new_run_tracker,
                                                               fake_wandb):
        image = pimg.new("RGB", (2, 2))
        new_run_tracker.log_table("examples", [dict(image=image, text="a", flag=None),
                                               dict(image=image, text="b", flag=True)],
                                  step=4, split="val")
        [(payload, step)] = fake_wandb.log_calls
        assert step == 4 and list(payload) == ["val/examples"]
        table = payload["val/examples"]
        assert table.columns == ["image", "text", "flag"]
        assert [row[1:] for row in table.data] == [["a", None], ["b", True]]
        assert isinstance(table.data[0][0], fake_wandb.Image)
        assert table.data[0][0].image is image

    def test_unsupported_cell_type_raises(self, new_run_tracker):
        with pytest.raises(TypeError, match="'x'"):
            new_run_tracker.log_table("examples", [dict(x=np.zeros(2))], step=0)

    def test_rows_with_different_keys_raise(self, new_run_tracker):
        with pytest.raises(ValueError):
            new_run_tracker.log_table("examples", [dict(a=1), dict(b=1)], step=0)

    def test_no_rows_raise(self, new_run_tracker):
        with pytest.raises(ValueError):
            new_run_tracker.log_table("examples", [], step=0)


class TestWandbTrackerRunSelection:
    def test_a_new_run_stores_its_id(self, fake_wandb, tmp_path):
        run_id_path = tmp_path / "experiment" / WANDB_RUN_ID_FILE_NAME
        WandbTracker(run_id_path, resume=None, run_name="name", config=dict(a=1))
        [kwargs] = fake_wandb.init_calls
        assert (kwargs["id"], kwargs["resume"], kwargs["name"], kwargs["config"]) == (
            None, None, "name", dict(a=1))
        assert run_id_path.read_text() == fake_wandb.NEW_RUN_ID

    def test_allow_without_a_stored_id_starts_a_new_run(self, fake_wandb, tmp_path):
        WandbTracker(tmp_path / WANDB_RUN_ID_FILE_NAME, resume="allow", run_name="name",
                     config={})
        [kwargs] = fake_wandb.init_calls
        assert kwargs["id"] is None and kwargs["resume"] is None

    def test_must_continues_the_stored_run_without_changing_its_name_and_configuration(
            self, fake_wandb, tmp_path):
        run_id_path = tmp_path / WANDB_RUN_ID_FILE_NAME
        run_id_path.write_text("abc\n")
        tracker = WandbTracker(run_id_path, resume="must")
        [kwargs] = fake_wandb.init_calls
        assert (kwargs["id"], kwargs["resume"], kwargs["name"], kwargs["config"]) == (
            "abc", "must", None, None)
        # A step before the next step of the continued run is clamped to it.
        tracker.log_scalars(dict(amF1=0.5), step=3, split="test_best")
        assert fake_wandb.log_calls == [({"test_best/amF1": 0.5}, fake_wandb.CONTINUED_RUN_STEP)]

    def test_must_without_a_stored_id_raises(self, fake_wandb, tmp_path):
        with pytest.raises(FileNotFoundError):
            WandbTracker(tmp_path / WANDB_RUN_ID_FILE_NAME, resume="must")
        assert fake_wandb.init_calls == []


class TestRunSummary:
    def test_run_path_is_the_project_and_the_stored_run_id(self, tmp_path, monkeypatch):
        monkeypatch.setenv("WANDB_PROJECT", "irap-bih")
        get_wandb_run_id_path(tmp_path).write_text("abc")
        assert get_wandb_run_path(tmp_path) == "irap-bih/abc"

    def test_an_experiment_without_a_run_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_wandb_run_path(tmp_path)

    def test_summary_items_have_the_keys_of_logged_scalars(self):
        items = to_summary_items({"test_best": dict(amF1=np.float64(0.5), mF1=dict(a=0.4),
                                                    cm=np.eye(2))})
        assert items == {"test_best/amF1": 0.5, "test_best/mF1.a": 0.4}

    def test_summary_items_with_equal_keys_raise(self):
        with pytest.raises(ValueError):
            to_summary_items({"a/b": dict(c=1), "a": {"b/c": 2}})

    def test_the_summary_of_a_finished_run_is_updated(self, fake_wandb):
        run = fake_wandb.add_api_run("p/abc", "finished")
        update_wandb_run_summary("p/abc", {"test_best/amF1": 0.5})
        assert run.summary_updates == [{"test_best/amF1": 0.5}]

    def test_a_dry_run_writes_nothing(self, fake_wandb):
        run = fake_wandb.add_api_run("p/abc", "finished")
        update_wandb_run_summary("p/abc", {"test_best/amF1": 0.5}, dry_run=True)
        assert run.summary_updates == []

    def test_the_summary_of_a_running_run_is_not_updated(self, fake_wandb):
        run = fake_wandb.add_api_run("p/abc", "running")
        with pytest.raises(RuntimeError, match="running"):
            update_wandb_run_summary("p/abc", {"test_best/amF1": 0.5})
        assert run.summary_updates == []
