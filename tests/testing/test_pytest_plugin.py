"""The opt-in pytest plugin: JAX numeric state per test, the x64 collection guard, device markers.

Each case runs a separate pytest process through ``pytester``, because the plugin's subject is
process-wide JAX state.
"""

from __future__ import annotations

import re

import pytest

from substrax.testing import run_python


PLUGIN = (
    "-p",
    "substrax.testing.pytest_plugin",
    "-p",
    "no:randomly",
    "-p",
    "no:cacheprovider",
    "--strict-markers",
)


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest_subprocess(*PLUGIN, *args)


def test_an_x64_marked_test_runs_in_float64_and_the_next_test_does_not(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        test_dtypes="""
        import jax.numpy as jnp
        import pytest

        @pytest.mark.x64
        def test_marked():
            assert jnp.ones(1).dtype == jnp.float64

        def test_unmarked():
            assert jnp.ones(1).dtype == jnp.float32
        """
    )

    _run(pytester).assert_outcomes(passed=2)


_LEAKING_TESTS = """
    import jax
    import jax.numpy as jnp

    ORIGINAL_PRECISION = jax.config.jax_default_matmul_precision

    def test_flips_global_state():
        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_default_matmul_precision", "highest")

    def test_sees_the_original_state():
        assert jnp.ones(1).dtype == jnp.float32
        assert jax.config.jax_default_matmul_precision == ORIGINAL_PRECISION
"""


def test_a_test_that_changes_global_config_fails_and_the_next_test_sees_the_original(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_leak=_LEAKING_TESTS)

    result = _run(pytester)

    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(
        ["*changed global jax configuration*jax_default_matmul_precision*jax_enable_x64*"]
    )


def test_a_test_that_sets_back_its_own_change_passes(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_restoring="""
        import jax

        from substrax.testing import restored_jax_config

        def test_changes_and_restores():
            with restored_jax_config():
                jax.config.update("jax_enable_x64", True)
        """
    )

    _run(pytester).assert_outcomes(passed=1)


def test_without_the_plugin_the_same_change_leaks_into_the_next_test(
    pytester: pytest.Pytester,
) -> None:
    """Control: the restoration above is the plugin's doing."""
    pytester.makepyfile(test_leak=_LEAKING_TESTS)

    pytester.runpytest_subprocess("-p", "no:randomly", "-p", "no:cacheprovider").assert_outcomes(
        passed=1, failed=1
    )


def test_x64_left_on_by_a_module_at_import_fails_the_session(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_module_level="""
        import jax

        jax.config.update("jax_enable_x64", True)

        def test_anything():
            pass
        """
    )

    result = _run(pytester)

    assert result.ret != pytest.ExitCode.OK
    assert "jax_enable_x64 is on after collection" in result.stdout.str() + result.stderr.str()


def test_a_session_started_in_x64_is_not_refused(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JAX_ENABLE_X64", "1")
    pytester.makepyfile(
        test_x64_lane="""
        import jax.numpy as jnp

        def test_float64_by_default():
            assert jnp.ones(1).dtype == jnp.float64
        """
    )

    _run(pytester).assert_outcomes(passed=1)


_DEVICE_TESTS = """
    import jax
    import pytest

    @pytest.mark.devices(2)
    def test_needs_two_devices():
        assert jax.device_count() >= 2

    @pytest.mark.devices(1, kind="gpu")
    def test_needs_a_gpu():
        pass
"""


@pytest.mark.parametrize(("visible", "passed"), [("1", 0), ("2", 1), ("8", 1)])
def test_a_devices_marker_runs_only_with_enough_devices_of_its_kind(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, visible: str, passed: int
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_NUM_CPU_DEVICES", visible)
    pytester.makepyfile(test_devices=_DEVICE_TESTS)

    result = _run(pytester, "-rs")

    result.assert_outcomes(passed=passed, skipped=2 - passed)
    result.stdout.fnmatch_lines([f"*needs 1 gpu device*{visible} cpu*"])


def test_an_accelerator_marker_skips_on_the_cpu(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    pytester.makepyfile(
        test_accelerator="""
        import pytest

        @pytest.mark.accelerator
        def test_any_accelerator():
            pass

        @pytest.mark.accelerator(kind="gpu")
        def test_a_gpu():
            pass
        """
    )

    _run(pytester).assert_outcomes(skipped=2)


_SKIPPED_AT_THE_TEST = """\
import pytest

@pytest.mark.accelerator(kind="gpu")
def test_first_gpu():
    pass

@pytest.mark.accelerator(kind="gpu")
def test_second_gpu():
    pass

@pytest.mark.devices(2, kind="gpu")
def test_two_gpus():
    pass
"""


def _summary_line(source: str, test_name: str, reason: str) -> str:
    """The ``-rs`` line pytest prints for a test skipped at its own location."""
    lines = source.splitlines()
    definition = lines.index(f"def {test_name}():")
    # pytest reports a function at its first decorator, as the code object's first line.
    first = definition
    while first > 0 and lines[first - 1].startswith("@"):
        first -= 1
    return re.escape(f"SKIPPED [1] test_skips.py:{first + 1}: {reason}")


def test_a_device_skip_is_reported_at_the_test_not_the_plugin(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    pytester.makepyfile(test_skips=_SKIPPED_AT_THE_TEST)

    result = _run(pytester, "-rs")

    result.assert_outcomes(skipped=3)
    result.stdout.re_match_lines(
        [
            _summary_line(_SKIPPED_AT_THE_TEST, "test_first_gpu", "needs a gpu backend"),
            _summary_line(_SKIPPED_AT_THE_TEST, "test_second_gpu", "needs a gpu backend"),
            _summary_line(_SKIPPED_AT_THE_TEST, "test_two_gpus", "needs 2 gpu device(s)"),
        ]
    )
    result.stdout.no_fnmatch_line("*pytest_plugin.py*")


@pytest.mark.parametrize(
    "marker",
    [
        "devices()",
        "devices('two')",
        "devices(0)",
        "devices(True)",
        "devices(2.5)",
        "devices(2, kind='quantum')",
        "devices(2, 3)",
        "accelerator(kind='quantum')",
        "accelerator('gpu', 'tpu')",
    ],
)
def test_a_malformed_device_marker_is_a_usage_error(pytester: pytest.Pytester, marker: str) -> None:
    pytester.makepyfile(
        test_marker=f"""
        import pytest

        @pytest.mark.{marker}
        def test_marked():
            pass
        """
    )

    assert _run(pytester).ret == pytest.ExitCode.USAGE_ERROR


def test_devices_marker_accepts_pep357_integer(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_NUM_CPU_DEVICES", "1")
    pytester.makepyfile(
        test_np_devices="""
        import numpy as np
        import pytest

        @pytest.mark.devices(np.int64(1))
        def test_marked():
            pass
        """
    )

    _run(pytester).assert_outcomes(passed=1)


def test_the_output_dir_fixture_points_the_output_variable_at_a_fresh_directory(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AVITAI_OUTPUT_DIR", raising=False)
    pytester.makepyfile(
        test_outputs="""
        import os

        from substrax.artifacts import OUTPUT_DIR_ENV, resolve_output_dir

        def test_uses_the_fixture(output_dir, tmp_path):
            assert output_dir.is_dir()
            assert output_dir.parent == tmp_path
            assert os.environ[OUTPUT_DIR_ENV] == str(output_dir)
            assert resolve_output_dir("figures").path == (output_dir / "figures").resolve()

        def test_the_variable_is_gone_afterwards():
            assert OUTPUT_DIR_ENV not in os.environ
        """
    )

    _run(pytester).assert_outcomes(passed=2)


def test_the_key_fixtures_come_from_seed_42(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_keys="""
        import jax
        import numpy as np

        from substrax.rng import rngs_from_seed, STANDARD_STREAMS
        from substrax.testing.pytest_plugin import FIXTURE_SEED

        def test_rng_key(rng_key):
            assert jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key)
            assert np.array_equal(
                jax.random.key_data(rng_key), jax.random.key_data(jax.random.key(FIXTURE_SEED))
            )

        def test_rngs(rngs):
            expected = rngs_from_seed(FIXTURE_SEED, streams=STANDARD_STREAMS)
            for name in STANDARD_STREAMS:
                assert name in rngs
                assert np.array_equal(
                    jax.random.key_data(getattr(rngs, name)()),
                    jax.random.key_data(getattr(expected, name)()),
                )
        """
    )

    _run(pytester).assert_outcomes(passed=2)


_IMPORT_PROBE = (
    "import sys; import {module}; loaded = 'jax' in sys.modules; "
    "from substrax.testing import report; report(loaded)"
)


@pytest.mark.parametrize(
    "module",
    [
        "substrax.testing",
        "substrax.testing.pytest_plugin",
        "substrax.testing.example_suite",
        "substrax.notebooks",
    ],
)
def test_importing_the_testing_package_imports_no_jax(module: str) -> None:
    """Each module says it imports no jax: jax reads its settings from the environment at import."""
    result = run_python(_IMPORT_PROBE.format(module=module), timeout=180.0)

    assert result.check().report_as(bool) is False


def test_the_import_probe_detects_jax() -> None:
    """Control: the same probe reports jax for a subpackage that imports it."""
    result = run_python(_IMPORT_PROBE.format(module="substrax.devices"), timeout=180.0)

    assert result.check().report_as(bool) is True
