"""Tests of the `--pre` expressions in the README that make the data strings of earlier runs,
without the `use_ncontext_filter` argument, load the iRAP-BH segments of the N-context filter."""

import re
from pathlib import Path

import pytest

import vidlu_irap_gaim
from vidlu.factories import factories

README_PATH = Path(vidlu_irap_gaim.__file__).parent / "README.md"


class FactoryCalled(Exception):
    pass


def raise_factory_called(*args, **kwargs):
    raise FactoryCalled(args, kwargs)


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
    assert call.value.args == ((), dict(use_ncontext_filter=True))


@pytest.mark.parametrize("data_string, use_ncontext_filter", [
    ("irap_gaim.make_vlm_bh_data()", True),
    ("irap_gaim.make_vlm_bih_data(detail_level='attr')", True),
    ("irap_gaim.make_vlm_bh_data(use_ncontext_filter=False)", False)])
def test_readme_pre_expression_defines_the_former_vlm_bh_data_factories(
        monkeypatch, data_string, use_ncontext_filter):
    monkeypatch.setattr(vidlu_irap_gaim, "make_vlm_data", raise_factory_called)
    # The `--pre` expression sets them on the module, and monkeypatch removes them afterwards.
    for name in ("make_vlm_bh_data", "make_vlm_bih_data"):
        monkeypatch.setattr(vidlu_irap_gaim, name, None, raising=False)
    namespace = factories.make_namespace("", get_readme_pre_expression("make_vlm_bh_data"))
    with pytest.raises(FactoryCalled) as call:
        factories.factory_eval(data_string, namespace)
    args, kwargs = call.value.args
    assert args == ("iRAP-BH",)
    assert kwargs.pop("use_ncontext_filter") == use_ncontext_filter
    assert kwargs == ({"detail_level": "attr"} if "detail_level" in data_string else {})
