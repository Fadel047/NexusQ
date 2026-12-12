# NexusQ Core

The `core` module provides the fundamental types and utilities shared across the NexusQ library.

## Components

| Component | Description |
|---|---|
| `types/numeric.hpp` | Fundamental numeric types and utilities |
| `types/date.hpp` | Calendar date representation using C++20 Chrono |
| `types/time.hpp` | Time-of-day representation |
| `types/identifiers.hpp` | Strongly typed identifiers |
| `errors/exceptions.hpp` | NexusQ exception hierarchy |
| `version.hpp` | Library version information |

## Design principles

- C++20 standard.
- Minimal dependencies, relying primarily on the standard library.
- Strong typing where it improves correctness.
- Lightweight, reusable interfaces.
- No dependency on other NexusQ modules.

## Exception contract

Errors raised explicitly by NexusQ derive from `nexusq::core::NexusQError`,
which derives from `std::runtime_error`. Catch the most specific type first.

| Type | When to catch it |
| --- | --- |
| `InvalidArgumentError` | Invalid input, unsupported convention or currency, missing or duplicate quote |
| `OutOfRangeError` | Date arithmetic outside the supported calendar or an invalid schedule index. This derives from `InvalidArgumentError`. |
| `InvalidStateError` | An operation cannot proceed in the current state, for example after a sequence is exhausted |
| `NumericalError` | A numerical operation fails, including non-convergence or an unrepresentable result |
| `NotImplementedError` | A requested feature is explicitly unimplemented |

Callers previously catching `std::invalid_argument` or `std::out_of_range`
should use `InvalidArgumentError` for input validation, or `OutOfRangeError`
for dates and indices. Sequence exhaustion now raises `InvalidStateError`
in place of `std::overflow_error`. An invalid stored period unit also raises
`InvalidStateError`. Exceptions from user callbacks and allocation failures
propagate unchanged.

## Testing

Core unit tests are maintained in the root `tests/` directory and use GoogleTest.

## Namespace

All core components are defined in:

`nexusq::core`
