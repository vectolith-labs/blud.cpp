#include <blud/blud.hpp>
#include <cassert>
int main() {
    blud::Runtime runtime({.instance_name = "test"});
    assert(runtime.state() == blud::RuntimeState::stopped);
    assert(runtime.config().instance_name == "test");
    assert(runtime.start());
    assert(runtime.state() == blud::RuntimeState::running);
    assert(!runtime.start());
    runtime.stop();
    assert(runtime.state() == blud::RuntimeState::stopped);
    runtime.stop();
    assert(runtime.state() == blud::RuntimeState::stopped);
    const auto ok = blud::Result<int>::success(42);
    assert(ok.has_value() && ok.value() == 42);
    const auto err = blud::Result<int>::failure("test_error", "expected failure");
    assert(!err.has_value() && err.error().code == "test_error");
    return 0;
}
