import importlib
import sys

import pytest

import tenant_copilot

LAYERS = ["core", "domain", "rag", "tools", "agents", "graph", "persistence", "observability", "api"]


def test_python_version_is_312_or_newer() -> None:
    assert sys.version_info >= (3, 12)


def test_package_exposes_version() -> None:
    assert tenant_copilot.__version__ == "0.1.0"


@pytest.mark.parametrize("layer", LAYERS)
def test_every_layer_is_importable(layer: str) -> None:
    assert importlib.import_module(f"tenant_copilot.{layer}") is not None
