#pragma once
#include "blud/agent.hpp"
#include "blud/cancellation.hpp"
#include "blud/result.hpp"
#include <functional>
#include <memory>
#include <string_view>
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
    Result<void> set_agent(std::shared_ptr<Agent> agent);
    Result<AgentResponse> run(const std::string& session_id, const std::string& input,
                              const CancellationToken& cancellation = {},
                              std::function<void(std::string_view)> on_partial = {});
private:
    RuntimeConfig config_;
    RuntimeState state_{RuntimeState::stopped};
    std::shared_ptr<Agent> agent_;
};
} // namespace blud
