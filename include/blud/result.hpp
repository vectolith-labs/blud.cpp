#pragma once
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace blud {
struct Error {
    std::string code;
    std::string message;
};

template <typename T>
class Result {
public:
    static Result success(T value) { return Result(std::move(value), std::nullopt); }
    static Result failure(std::string code, std::string message) {
        return Result(std::nullopt, Error{std::move(code), std::move(message)});
    }
    [[nodiscard]] bool has_value() const noexcept { return value_.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return has_value(); }
    [[nodiscard]] const T& value() const { return value_.value(); }
    [[nodiscard]] T& value() { return value_.value(); }
    [[nodiscard]] T&& take_value() { return std::move(value_.value()); }
    [[nodiscard]] const Error& error() const { return error_.value(); }
private:
    Result(std::optional<T> value, std::optional<Error> error)
        : value_(std::move(value)), error_(std::move(error)) {}
    std::optional<T> value_;
    std::optional<Error> error_;
};

template <>
class Result<void> {
public:
    static Result success() { return Result(std::nullopt); }
    static Result failure(std::string code, std::string message) {
        return Result(Error{std::move(code), std::move(message)});
    }
    [[nodiscard]] bool has_value() const noexcept { return !error_.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return has_value(); }
    [[nodiscard]] const Error& error() const { return error_.value(); }
private:
    explicit Result(std::optional<Error> error) : error_(std::move(error)) {}
    explicit Result(Error error) : error_(std::move(error)) {}
    std::optional<Error> error_;
};
} // namespace blud
