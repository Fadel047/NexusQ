# NexusQ - math

Module of the NexusQ quantitative finance library.

## Responsibilities

To be defined as the module is developed.

## Nonlinear least squares

Include `<quant/math/solvers/levenberg_marquardt.hpp>`. Call
`levenberg_marquardt(residual, initial, settings)` with a vector of
parameters and a function returning a fixed-size residual vector.
The solver returns parameters, residuals and the number of accepted steps.
The default settings allow 100 iterations and use a centered difference
step of `1e-4 * max(1, abs(x[j]))`. Each damped step uses augmented QR
with unit-norm Jacobian columns. The solved step is mapped back into
the original parameter units. The final rank check uses the same scaling.

`scaled_pivot_ratio` is the smallest absolute diagonal of R divided by the
largest in the column-pivoted QR of the normalized Jacobian. It lies in
(0, 1] for successful fits. Values near zero indicate nearly dependent
sensitivities. This diagnostic measures column dependence and does not
capture absolute sensitivity or give the exact matrix condition number.

The stopping test compares the largest absolute projection of residuals
onto a normalized Jacobian column, divided by the square root of the
observation count, to `tolerance` (default 1e-9). This is a stationarity
test. Inspect the remaining residuals separately. Rank deficiency,
stalled steps and an exhausted iteration budget raise `NumericalError`.

## Structure

- include/: public headers
- src/: implementation files
- tests/: module tests
