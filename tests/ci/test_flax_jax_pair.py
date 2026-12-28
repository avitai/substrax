"""The declared flax and jax ranges resolve to a pair that works together.

flax builds its Variable primitives on ``jax.experimental.hijax``, whose class names change
between jax releases. flax 0.12.9 fails on ``from flax import nnx`` with jax 0.11.2 and later;
0.12.10 is the first release that reads the name the installed jax exports.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from packaging.requirements import Requirement
from packaging.version import Version


REPO_ROOT = Path(__file__).resolve().parents[2]


def _requirements(name: str) -> list[Requirement]:
    """Return the base and cuda12 requirements on one package."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    declared = [*project["dependencies"], *project["optional-dependencies"]["cuda12"]]
    return [parsed for parsed in map(Requirement, declared) if parsed.name == name]


def test_flax_variables_run_on_the_resolved_jax() -> None:
    """Creating, reading and writing a Variable binds each primitive flax defines on hijax."""
    counter = nnx.Variable(jnp.zeros(()))

    @nnx.jit
    def increment(variable: nnx.Variable[jax.Array]) -> None:
        variable[...] = variable[...] + 1.0

    increment(counter)

    assert counter[...] == 1.0


def test_the_flax_floor_excludes_the_release_that_breaks_on_newer_jax() -> None:
    (flax,) = _requirements("flax")

    assert Version("0.12.9") not in flax.specifier
    assert Version("0.12.10") in flax.specifier


@pytest.mark.parametrize(("name", "count"), [("jax", 2), ("jaxlib", 1)])
def test_jax_is_capped_below_0_12_2_until_flax_5709_releases(name: str, count: int) -> None:
    """Cap jax/jaxlib below 0.12.2 until a flax release ships b3243f77 (google/flax#5709, #186)."""
    requirements = _requirements(name)

    assert len(requirements) == count
    for requirement in requirements:
        assert {clause.operator for clause in requirement.specifier} == {">=", "<"}, str(
            requirement
        )
        assert Version("0.12.1") in requirement.specifier
        assert Version("0.12.2") not in requirement.specifier
