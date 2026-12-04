import pytest


@pytest.fixture
def training_args():
    # Imported here, since pytest loads conftests before collecting, and importing
    # `vidlu.training.trainers` fixes its `NUM_WORKERS`, which `vidlu_irap_gaim/tests/conftest.py`
    # sets through the environment.
    from vidlu.experiments.experiment import TrainingExperimentFactoryArgs

    return TrainingExperimentFactoryArgs(
        data="make_data()", input_adapter="standardize", model="Model,width=2",
        trainer="trainer", metrics="accuracy", params=None, attach="[]", imports="", pre="",
        experiment_suffix="a", quick_eval_count=50, resume=None, tracker=None, device=None,
        verbosity=2, deterministic=False, factory_version=2, distributed=None, main_metrics="",
        seed=1)
