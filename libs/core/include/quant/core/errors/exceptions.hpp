
#pragma once

#include <stdexcept>

namespace nexusq::core {

class NexusQError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class InvalidArgumentError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class OutOfRangeError : public InvalidArgumentError {
public:
    using InvalidArgumentError::InvalidArgumentError;
};

class InvalidStateError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class NumericalError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

class NotImplementedError : public NexusQError {
public:
    using NexusQError::NexusQError;
};

} // namespace nexusq::core
