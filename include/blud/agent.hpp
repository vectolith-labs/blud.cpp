#pragma once
#include "blud/cancellation.hpp"
#include "blud/memory.hpp"
#include "blud/provider.hpp"
#include "blud/tools.hpp"
#include <functional>
#include <memory>
#include <string_view>
namespace blud {
struct AgentConfig { std::string system_prompt{"You are BLUD, a helpful autonomous assistant."}; unsigned max_steps{8}; unsigned max_tokens{1024}; double temperature{0.2}; };
class Agent {
public:
    Agent(std::shared_ptr<ModelProvider> provider, std::shared_ptr<MemoryStore> memory,
          std::shared_ptr<ToolRegistry> tools, std::shared_ptr<const ToolPermissionPolicy> permissions,
          AgentConfig config = {});
    Result<AgentResponse> run(const std::string& session_id, const std::string& user_input,
                              const CancellationToken& cancellation = {},
                              std::function<void(std::string_view)> on_partial = {});
private:
    std::shared_ptr<ModelProvider> provider_;
    std::shared_ptr<MemoryStore> memory_;
    std::shared_ptr<ToolRegistry> tools_;
    std::shared_ptr<const ToolPermissionPolicy> permissions_;
    AgentConfig config_;
};
}
