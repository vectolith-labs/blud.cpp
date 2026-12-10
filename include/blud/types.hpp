#pragma once
#include <functional>
#include <string>
#include <string_view>
#include <vector>
namespace blud {
enum class MessageRole { system, user, assistant, tool };
struct ToolCall { std::string id; std::string name; std::string arguments; };
struct Message {
    MessageRole role{MessageRole::user};
    std::string content;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
};
struct GenerationRequest {
    std::vector<Message> messages;
    unsigned max_tokens{1024};
    double temperature{0.2};
    std::function<bool()> cancelled;
    // Receives the cumulative decoded completion after each generated token.
    std::function<void(std::string_view)> on_partial;
    // Generation stops before the first matching sequence, if any.
    std::vector<std::string> stop_sequences;
};
struct GenerationResponse { std::string text; std::vector<ToolCall> tool_calls; bool finished{true}; std::size_t generated_tokens{0}; };
struct AgentResponse { std::string text; std::vector<Message> transcript; unsigned steps{0}; };
}

