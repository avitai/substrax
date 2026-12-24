# Validation

Host-side PEP 357 (`operator.index`) integer validators shared across the stack. Importing
`substrax.validation` loads only the Python standard library.

Both `validate_positive_int` and `validate_non_negative_int` accept plain Python `int`,
NumPy integer scalars (`np.int64`), and concrete 0-D JAX integer arrays, returning a plain
Python `int`. They refuse `bool`, `np.bool_`, floating-point values, non-scalar arrays, and
traced JAX arrays with `TypeError`, and refuse out-of-range integers with `ValueError`.

::: substrax.validation
