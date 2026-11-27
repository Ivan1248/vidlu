"""Tests of the required `use_ncontext_filter` argument of the BH data factories, and of the
`--pre` expression in the README that makes data strings without the argument use the filter."""

import re
from pathlib import Path

import pytest

import vidlu_irap_gaim
from vidlu.factories import factories
from vidlu_irap_gaim.vlm.finetuning import dataset as vlm_dataset

README_PATH = Path(vidlu_irap_gaim.__file__).parent / "README.md"


class FactoryCalled(Exception):
    pass


def raise_factory_called(**kwargs):
    raise FactoryCalled(kwargs)


def get_readme_pre_expression(factory_name):
    """Returns the `--pre` expression of the README that replaces `irap_gaim.<factory_name>`."""
    match = re.search(rf'--pre "(irap_gaim\.{factory_name} = [^"]*)"', README_PATH.read_text("utf-8"))
    assert match is not None, f"No --pre expression for {factory_name} in {README_PATH}."
    return match.group(1)


@pytest.mark.parametrize("data_string", ["irap_gaim.make_bh_data()", "irap_gaim.make_bih_data()"])
def test_readme_pre_expression_makes_bare_bh_data_strings_filtered(monkeypatch, data_string):
    monkeypatch.setattr(vidlu_irap_gaim, "make_bh_data", raise_factory_called)
    monkeypatch.setattr(vidlu_irap_gaim, "make_bih_data", raise_factory_called)
    namespace = factories.make_namespace("", get_readme_pre_expression("make_bh_data"))
    with pytest.raises(FactoryCalled) as call:
        factories.factory_eval(data_string, namespace)
    assert call.value.args[0] == dict(use_ncontext_filter=True)


def test_make_vlm_bh_data_requires_use_ncontext_filter():
    with pytest.raises(TypeError, match="use_ncontext_filter"):
        vlm_dataset.make_vlm_bh_data()


@pytest.mark.parametrize("use_ncontext_filter", [False, True])
def test_make_vlm_bh_data_passes_use_ncontext_filter(monkeypatch, use_ncontext_filter):
    monkeypatch.setattr(vlm_dataset, "make_bh_data", raise_factory_called)
    with pytest.raises(FactoryCalled) as call:
        vlm_dataset.make_vlm_bh_data(use_ncontext_filter=use_ncontext_filter, frame_fit=None)
    assert call.value.args[0] == dict(use_ncontext_filter=use_ncontext_filter, frame_fit=None)
