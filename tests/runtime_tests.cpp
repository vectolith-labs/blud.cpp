#include <blud/blud.hpp>
#include <cassert>
#include <filesystem>
#include <memory>
#include <string>
class FakeProvider final : public blud::ModelProvider {
public:
    std::string_view name() const noexcept override { return "fake"; }
    blud::Result<blud::GenerationResponse> generate(const blud::GenerationRequest& request) override {
        ++calls;
        if (request.on_partial) request.on_partial("partial");
        if (request.cancelled && request.cancelled())
            return blud::Result<blud::GenerationResponse>::failure("cancelled", "cancelled during provider generation");
        if (calls == 1 && use_tool)
            return blud::Result<blud::GenerationResponse>::success({"", {{"call-1", tool_name, "hello"}}, false});
        return blud::Result<blud::GenerationResponse>::success({"completed", {}, true});
    }
    int calls{0};
    bool use_tool{false};
    std::string tool_name{"echo"};
};
class AllowTools final : public blud::ToolPermissionPolicy {
public:
    bool authorize(const blud::ToolDefinition&, const blud::ToolCall&) const override { return true; }
};
int main() {
    const auto parsed_tool = blud::parse_tool_output(R"(before<blud:tool name="echo">
{"value":42}
</blud:tool>after)");
    assert(parsed_tool.text == "beforeafter");
    assert(parsed_tool.tool_calls.size() == 1);
    assert(parsed_tool.tool_calls[0].name == "echo");
    assert(parsed_tool.tool_calls[0].arguments == R"({"value":42})");
    const auto malformed_tool = blud::parse_tool_output(
        R"(<blud:tool name="bad name">no</blud:tool>)");
    assert(malformed_tool.tool_calls.empty());
    assert(malformed_tool.text == R"(<blud:tool name="bad name">no</blud:tool>)");
    const auto invalid_json_tool = blud::parse_tool_output(
        R"(<blud:tool name="echo">{"value":}</blud:tool>)");
    assert(invalid_json_tool.tool_calls.empty());
    assert(!invalid_json_tool.text.empty());
    blud::Runtime runtime({.instance_name = "test", .max_agent_steps = 4});
    assert(runtime.state() == blud::RuntimeState::stopped);
    assert(runtime.start());
    assert(!runtime.start());
    runtime.stop();
    assert(runtime.state() == blud::RuntimeState::stopped);

    const auto ok = blud::Result<int>::success(42);
    assert(ok && ok.value() == 42);
    const auto err = blud::Result<int>::failure("test_error", "expected failure");
    assert(!err && err.error().code == "test_error");
    assert(blud::Result<void>::success());

    auto provider = std::make_shared<FakeProvider>();
    auto memory = std::make_shared<blud::InMemoryStore>();
    auto tools = std::make_shared<blud::ToolRegistry>();
    auto policy = std::make_shared<AllowTools>();
    assert(tools->add({"echo", "Echo input", false, [](const std::string& s) {
        return blud::Result<std::string>::success(s);
    }, R"({"type":"object","properties":{"text":{"type":"string"}}})"}));
    const auto tool_descriptions = tools->describe();
    assert(tool_descriptions.size() == 1 && tool_descriptions[0].name == "echo");
    assert(tool_descriptions[0].parameters_schema == R"({"type":"object","properties":{"text":{"type":"string"}}})");
    provider->use_tool = true;
    blud::Agent agent(provider, memory, tools, policy);
    std::size_t partials = 0;
    auto response = agent.run("session-1", "hello", {}, [&](std::string_view text) {
        assert(text == "partial");
        ++partials;
    });
    assert(response && response.value().text == "completed");
    assert(provider->calls == 2);
    assert(partials == 2);
    auto history = memory->load("session-1");
    assert(history && history.value().size() == 4);
    assert(history.value()[1].tool_calls.size() == 1);
    assert(runtime.set_agent(std::make_shared<blud::Agent>(agent)));
    assert(runtime.start());
    std::size_t runtime_partials = 0;
    auto runtime_response = runtime.run("runtime-session", "hello through runtime", {},
        [&](std::string_view text) { assert(text == "partial"); ++runtime_partials; });
    assert(runtime_response && runtime_response.value().text == "completed");
    assert(runtime_partials == 1);
    runtime.stop();
    assert(!runtime.run("runtime-session", "must fail"));

    blud::InMemoryTaskStore tasks;
    assert(tasks.insert({"task-1", "do work"}));
    assert(tasks.transition("task-1", blud::TaskState::queued, blud::TaskState::running));
    assert(tasks.complete("task-1", "done"));
    auto task = tasks.get("task-1");
    assert(task && task.value().state == blud::TaskState::succeeded);
    assert(!tasks.transition("task-1", blud::TaskState::succeeded, blud::TaskState::running));

    auto task_store = std::make_shared<blud::InMemoryTaskStore>();
    assert(task_store->insert({"task-3", "execute me"}));
    blud::TaskExecutor working_executor(task_store);
    auto task_response = working_executor.execute("task-3", agent);
    assert(task_response && task_response.value().text == "completed");
    auto completed_task = task_store->get("task-3");
    assert(completed_task && completed_task.value().state == blud::TaskState::succeeded);

    auto protected_provider = std::make_shared<FakeProvider>();
    protected_provider->use_tool = true;
    protected_provider->tool_name = "dangerous";
    auto protected_tools = std::make_shared<blud::ToolRegistry>();
    assert(protected_tools->add({"dangerous", "Requires approval", true, [](const std::string&) {
        return blud::Result<std::string>::success("should not execute");
    }}));
    auto deny_policy = std::make_shared<blud::DenyAllUnapproved>();
    blud::Agent protected_agent(protected_provider, memory, protected_tools, deny_policy);
    auto denied = protected_agent.run("protected-session", "try tool");
    assert(!denied && denied.error().code == "permission_denied");

    blud::CancellationToken cancelled;
    cancelled.cancel();
    assert(cancelled.is_cancelled());
    auto cancelled_result = agent.run("session-2", "stop", cancelled);
    assert(!cancelled_result && cancelled_result.error().code == "cancelled");
    blud::CancellationToken during_generation;
    auto interrupted = agent.run("session-3", "cancel in provider", during_generation,
        [&](std::string_view) { during_generation.cancel(); });
    assert(!interrupted && interrupted.error().code == "cancelled");
    const auto store_root = std::filesystem::temp_directory_path() / "blud-cpp-durable-tests";
    std::filesystem::remove_all(store_root);
    {
        blud::FileMemoryStore durable_memory(store_root / "memory");
        blud::Message persisted{blud::MessageRole::assistant, "saved across restart", "assistant", "",
                                {{"call-1", "echo", "json=ok"}}};
        assert(durable_memory.append("session/with:unsafe-id", persisted));
    }
    {
        blud::FileMemoryStore durable_memory(store_root / "memory");
        auto restored = durable_memory.load("session/with:unsafe-id");
        assert(restored && restored.value().size() == 1);
        assert(restored.value()[0].content == "saved across restart");
        assert(restored.value()[0].tool_calls.size() == 1);
        assert(durable_memory.clear("session/with:unsafe-id"));
        auto cleared = durable_memory.load("session/with:unsafe-id");
        assert(cleared && cleared.value().empty());
    }
    {
        blud::FileTaskStore durable_tasks(store_root / "tasks");
        assert(durable_tasks.insert({"task/restart", "continue after restart"}));
        assert(durable_tasks.transition("task/restart", blud::TaskState::queued, blud::TaskState::running));
    }
    {
        blud::FileTaskStore durable_tasks(store_root / "tasks");
        auto restored = durable_tasks.get("task/restart");
        assert(restored && restored.value().state == blud::TaskState::running);
        assert(durable_tasks.complete("task/restart", "finished"));
        auto completed = durable_tasks.get("task/restart");
        assert(completed && completed.value().state == blud::TaskState::succeeded);
        assert(completed.value().output == "finished");
        assert(!durable_tasks.transition("task/restart", blud::TaskState::succeeded, blud::TaskState::running));
    }
    std::filesystem::remove_all(store_root);
    return 0;
}
