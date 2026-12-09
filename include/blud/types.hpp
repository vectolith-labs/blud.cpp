#pragma once
#include <string>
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
struct GenerationRequest { std::vector<Message> messages; unsigned max_tokens{1024}; double temperature{0.2}; };
struct GenerationResponse { std::string text; std::vector<ToolCall> tool_calls; bool finished{true}; };
struct AgentResponse { std::string text; std::vector<Message> transcript; unsigned steps{0}; };
}
