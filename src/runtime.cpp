#include "blud/runtime.hpp"
#include <utility>
namespace blud {
Runtime::Runtime(RuntimeConfig config) : config_(std::move(config)) {}
const RuntimeConfig& Runtime::config() const noexcept { return config_; }
RuntimeState Runtime::state() const noexcept { return state_; }
bool Runtime::start() noexcept {
    if (state_ == RuntimeState::running) return false;
    state_ = RuntimeState::running;
    return true;
}
void Runtime::stop() noexcept { state_ = RuntimeState::stopped; }
}
