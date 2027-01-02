"""Test helpers for JAX packages: fresh-interpreter runs and an opt-in pytest plugin.

``run_python`` runs code or a script in a child interpreter whose JAX settings the test chooses,
with everything the parent's shell exported about jax removed, and returns a ``ChildResult``. The
child sends its result with ``report``, on a channel no library writes to, and
``ChildResult.report_as`` reads it.
``cuda_is_visible`` probes the CUDA backend in such a child. ``restored_jax_config`` sets back the
global jax configuration a block changed. ``TraceCounter`` counts the traces a jitted function
takes and raises ``RetraceError`` when a block caused an unexpected number. A repository's example
tests are the plugin ``substrax.testing.example_suite``, configured in its pyproject and loaded
by ``substrax-notebooks test``. The plugin
``substrax.testing.pytest_plugin`` is
enabled from a ``conftest.py``: it adds the ``x64``, ``devices`` and ``accelerator`` markers and
fails a test that changes jax's global configuration, as jax's own test harness does.
``counted_calls`` counts the Python functions a block's own threads start, grouped by
``by_package``, and ``per_iteration`` takes the exact work per iteration from two pass lengths, for
tests that bound work by count instead of time; ``substrax.testing.jax_calls`` adds jax's
dispatches and placements to those counts. ``substrax.testing.compiles`` records the XLA programs
compiled inside a block and fails a block that compiled an unexpected number,
``substrax.testing.gradients`` checks a module's gradients against finite differences in float64,
``substrax.testing.jaxpr`` inspects traced jaxprs on CPU for live equality-based ``reduce_min`` /
``reduce_max`` gradients, and ``substrax.testing.accuracy`` accepts a
result by LAPACK's test ratios in units of its dtype's rounding (all four import jax, so the
package does not import them).
``substrax.testing.source_scans`` holds the contract checks a repository runs over its own source:
import-time logging and environment writes, and documented meshes without axis types.
Importing this package imports no jax.
"""

from substrax.testing.calls import (
    by_package,
    counted_calls,
    CountingFailedError,
    per_iteration,
    ToolIdsInUseError,
    UnevenCountError,
)
from substrax.testing.child_process import (
    ChildFailedError,
    ChildResult,
    cuda_is_visible,
    run_python,
)
from substrax.testing.child_report import report, REPORT_PATH_ENV
from substrax.testing.jax_config import restored_jax_config
from substrax.testing.traces import RetraceError, TraceCounter


__all__ = [
    "REPORT_PATH_ENV",
    "ChildFailedError",
    "ChildResult",
    "CountingFailedError",
    "RetraceError",
    "ToolIdsInUseError",
    "TraceCounter",
    "UnevenCountError",
    "by_package",
    "counted_calls",
    "cuda_is_visible",
    "per_iteration",
    "report",
    "restored_jax_config",
    "run_python",
]
