#include "blud/runtime.hpp"
#include "blud/agent.hpp"
#include "blud/tasks.hpp"
#include "blud/task_executor.hpp"
#include <utility>
#include <exception>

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
Result<void> Runtime::set_agent(std::shared_ptr<Agent> agent) {
    if (!agent) return Result<void>::failure("invalid_agent", "Cannot attach a null agent");
    if (state_ == RuntimeState::running) return Result<void>::failure("runtime_running", "Stop runtime before replacing its agent");
    agent_ = std::move(agent);
    return Result<void>::success();
}
Result<AgentResponse> Runtime::run(const std::string& session, const std::string& input,
                                   const CancellationToken& token,
                                   std::function<void(std::string_view)> on_partial) {
    if (state_ != RuntimeState::running)
        return Result<AgentResponse>::failure("runtime_stopped", "Runtime must be started before executing turns");
    if (!agent_) return Result<AgentResponse>::failure("agent_unconfigured", "No agent is attached to this runtime");
    return agent_->run(session, input, token, std::move(on_partial));
}

Result<void> ToolRegistry::add(ToolDefinition tool) {
    if (tool.name.empty()) return Result<void>::failure("invalid_tool", "Tool name cannot be empty");
    if (!tool.execute) return Result<void>::failure("invalid_tool", "Tool executor is required");
    if (tools_.contains(tool.name)) return Result<void>::failure("duplicate_tool", "Tool is already registered");
    tools_.emplace(tool.name, std::move(tool));
    return Result<void>::success();
}
const ToolDefinition* ToolRegistry::find(const std::string& name) const {
    const auto it = tools_.find(name);
    return it == tools_.end() ? nullptr : &it->second;
}
std::vector<ToolDescriptor> ToolRegistry::describe() const {
    std::vector<ToolDescriptor> descriptions;
    descriptions.reserve(tools_.size());
    for (const auto& [name, tool] : tools_)
        descriptions.push_back({name, tool.description, tool.requires_approval, tool.parameters_schema});
    return descriptions;
}

Result<std::vector<Message>> InMemoryStore::load(const std::string& id) {
    std::lock_guard lock(mutex_);
    const auto it = sessions_.find(id);
    return Result<std::vector<Message>>::success(it == sessions_.end() ? std::vector<Message>{} : it->second);
}
Result<void> InMemoryStore::append(const std::string& id, const Message& message) {
    if (id.empty()) return Result<void>::failure("invalid_session", "Session id cannot be empty");
    std::lock_guard lock(mutex_);
    sessions_[id].push_back(message);
    return Result<void>::success();
}
Result<void> InMemoryStore::clear(const std::string& id) {
    std::lock_guard lock(mutex_);
    sessions_.erase(id);
    return Result<void>::success();
}

Result<void> InMemoryTaskStore::insert(Task task) {
    if (task.id.empty()) return Result<void>::failure("invalid_task", "Task id cannot be empty");
    std::lock_guard lock(mutex_);
    if (tasks_.contains(task.id)) return Result<void>::failure("duplicate_task", "Task already exists");
    tasks_.emplace(task.id, std::move(task));
    return Result<void>::success();
}
Result<Task> InMemoryTaskStore::get(const std::string& id) {
    std::lock_guard lock(mutex_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return Result<Task>::failure("task_not_found", "Task does not exist");
    return Result<Task>::success(it->second);
}
Result<void> InMemoryTaskStore::transition(const std::string& id, TaskState expected, TaskState next) {
    std::lock_guard lock(mutex_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return Result<void>::failure("task_not_found", "Task does not exist");
    if (it->second.state != expected) return Result<void>::failure("invalid_transition", "Unexpected task state");
    const bool valid = (expected == TaskState::queued && (next == TaskState::running || next == TaskState::cancelled)) ||
                       (expected == TaskState::running && next == TaskState::cancelled);
    if (!valid) return Result<void>::failure("invalid_transition", "Unsupported task state transition");
    it->second.state = next;
    return Result<void>::success();
}
Result<void> InMemoryTaskStore::complete(const std::string& id, std::string output) {
    std::lock_guard lock(mutex_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return Result<void>::failure("task_not_found", "Task does not exist");
    if (it->second.state != TaskState::running) return Result<void>::failure("invalid_transition", "Only running tasks can succeed");
    it->second.output = std::move(output);
    it->second.state = TaskState::succeeded;
    return Result<void>::success();
}
Result<void> InMemoryTaskStore::fail(const std::string& id, std::string error) {
    std::lock_guard lock(mutex_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return Result<void>::failure("task_not_found", "Task does not exist");
    if (it->second.state != TaskState::running) return Result<void>::failure("invalid_transition", "Only running tasks can fail");
    it->second.error = std::move(error);
    it->second.state = TaskState::failed;
    return Result<void>::success();
}

Agent::Agent(std::shared_ptr<ModelProvider> provider, std::shared_ptr<MemoryStore> memory,
             std::shared_ptr<ToolRegistry> tools, std::shared_ptr<const ToolPermissionPolicy> permissions,
             AgentConfig config)
    : provider_(std::move(provider)), memory_(std::move(memory)), tools_(std::move(tools)),
      permissions_(std::move(permissions)), config_(std::move(config)) {}

Result<AgentResponse> Agent::run(const std::string& session, const std::string& input,
                                 const CancellationToken& token,
                                 std::function<void(std::string_view)> on_partial) {
    if (!provider_ || !memory_ || !tools_ || !permissions_)
        return Result<AgentResponse>::failure("invalid_agent", "Provider, memory, tools and permissions are required");
    if (session.empty() || input.empty())
        return Result<AgentResponse>::failure("invalid_input", "Session id and input are required");
    if (config_.max_steps == 0)
        return Result<AgentResponse>::failure("invalid_config", "max_steps must be greater than zero");

    auto loaded = memory_->load(session);
    if (!loaded) return Result<AgentResponse>::failure(loaded.error().code, loaded.error().message);
    std::string system_prompt = config_.system_prompt;
    const auto available_tools = tools_->describe();
    if (!available_tools.empty()) {
        system_prompt += "\n\nAvailable BLUD tools:\n";
        for (const auto& tool : available_tools) {
            system_prompt += "- " + tool.name + ": " + tool.description;
            system_prompt += tool.requires_approval ? " (explicit approval required)" : " (runtime policy still applies)";
            if (!tool.parameters_schema.empty()) system_prompt += " parameters: " + tool.parameters_schema;
            system_prompt += "\n";
        }
        system_prompt +=
            "\nTo request a tool, emit exactly this block and nothing else in the block:\n"
            "<blud:tool name=\"TOOL_NAME\">\n"
            "JSON_ARGUMENTS\n"
            "</blud:tool>\n"
            "Do not claim a tool ran. BLUD validates the name, arguments and permission before execution.";
    }
    std::vector<Message> transcript{{MessageRole::system, system_prompt, {}, {}, {}}};
    transcript.insert(transcript.end(), loaded.value().begin(), loaded.value().end());

    Message user{MessageRole::user, input, {}, {}, {}};
    auto stored = memory_->append(session, user);
    if (!stored) return Result<AgentResponse>::failure(stored.error().code, stored.error().message);
    transcript.push_back(user);

    for (unsigned step = 0; step < config_.max_steps; ++step) {
        if (token.is_cancelled()) return Result<AgentResponse>::failure("cancelled", "Agent execution cancelled");
        auto generated = Result<GenerationResponse>::failure("provider_exception", "Provider did not return a response");
        try {
            generated = provider_->generate({transcript, config_.max_tokens, config_.temperature,
                [&token] { return token.is_cancelled(); }, on_partial});
        } catch (const std::exception& error) {
            return Result<AgentResponse>::failure("provider_exception", error.what());
        } catch (...) {
            return Result<AgentResponse>::failure("provider_exception", "Provider threw a non-standard exception");
        }
        if (token.is_cancelled()) return Result<AgentResponse>::failure("cancelled", "Agent execution cancelled");
        if (!generated) return Result<AgentResponse>::failure(generated.error().code, generated.error().message);

        Message assistant{MessageRole::assistant, generated.value().text, {}, {}, generated.value().tool_calls};
        transcript.push_back(assistant);
        if (!assistant.content.empty() || !assistant.tool_calls.empty()) {
            auto saved = memory_->append(session, assistant);
            if (!saved) return Result<AgentResponse>::failure(saved.error().code, saved.error().message);
        }
        if (generated.value().tool_calls.empty())
            return Result<AgentResponse>::success({generated.value().text, transcript, step + 1});

        for (const auto& call : generated.value().tool_calls) {
            if (token.is_cancelled()) return Result<AgentResponse>::failure("cancelled", "Agent execution cancelled");
            const auto* tool = tools_->find(call.name);
            if (!tool) return Result<AgentResponse>::failure("unknown_tool", "Unregistered tool: " + call.name);
            bool authorized = false;
            try {
                authorized = permissions_->authorize(*tool, call);
            } catch (const std::exception& error) {
                return Result<AgentResponse>::failure("permission_policy_exception", error.what());
            } catch (...) {
                return Result<AgentResponse>::failure("permission_policy_exception", "Permission policy threw a non-standard exception");
            }
            if (!authorized)
                return Result<AgentResponse>::failure("permission_denied", "Tool not authorized: " + call.name);
            auto executed = Result<std::string>::failure("tool_exception", "Tool did not return a result");
            try {
                executed = tool->execute(call.arguments);
            } catch (const std::exception& error) {
                return Result<AgentResponse>::failure("tool_exception", error.what());
            } catch (...) {
                return Result<AgentResponse>::failure("tool_exception", "Tool threw a non-standard exception");
            }
            if (!executed) return Result<AgentResponse>::failure(executed.error().code, executed.error().message);
            Message tool_result{MessageRole::tool, executed.value(), call.name, call.id, {}};
            transcript.push_back(tool_result);
            auto saved = memory_->append(session, tool_result);
            if (!saved) return Result<AgentResponse>::failure(saved.error().code, saved.error().message);
        }
    }
    return Result<AgentResponse>::failure("step_limit", "Agent reached max_steps without a final response");
}

Result<AgentResponse> TaskExecutor::execute(const std::string& id, Agent& agent, const CancellationToken& token) {
    if (!store_) return Result<AgentResponse>::failure("invalid_task_store", "Task store is required");
    auto task = store_->get(id);
    if (!task) return Result<AgentResponse>::failure(task.error().code, task.error().message);
    if (token.is_cancelled()) {
        auto cancelled = store_->transition(id, TaskState::queued, TaskState::cancelled);
        if (!cancelled) return Result<AgentResponse>::failure(cancelled.error().code, cancelled.error().message);
        return Result<AgentResponse>::failure("cancelled", "Task cancelled before execution");
    }
    auto started = store_->transition(id, TaskState::queued, TaskState::running);
    if (!started) return Result<AgentResponse>::failure(started.error().code, started.error().message);
    auto result = agent.run(id, task.value().input, token);
    if (!result) {
        if (result.error().code == "cancelled") {
            auto cancelled = store_->transition(id, TaskState::running, TaskState::cancelled);
            if (!cancelled) return Result<AgentResponse>::failure(cancelled.error().code, cancelled.error().message);
        } else {
            auto failed = store_->fail(id, result.error().message);
            if (!failed) return Result<AgentResponse>::failure(failed.error().code, failed.error().message);
        }
        return Result<AgentResponse>::failure(result.error().code, result.error().message);
    }
    auto completed = store_->complete(id, result.value().text);
    if (!completed) return Result<AgentResponse>::failure(completed.error().code, completed.error().message);
    return result;
}

} // namespace blud
