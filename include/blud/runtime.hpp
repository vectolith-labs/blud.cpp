#pragma once
#include <string>
namespace blud {
struct RuntimeConfig {
    std::string instance_name{"blud"};
    unsigned max_agent_steps{8};
};
enum class RuntimeState { stopped, running };
class Runtime {
public:
    explicit Runtime(RuntimeConfig config = {});
    [[nodiscard]] const RuntimeConfig& config() const noexcept;
    [[nodiscard]] RuntimeState state() const noexcept;
    bool start() noexcept;
    void stop() noexcept;
private:
    RuntimeConfig config_;
    RuntimeState state_{RuntimeState::stopped};
};
} // namespace blud
