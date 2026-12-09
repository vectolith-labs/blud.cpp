#pragma once
#include <string>
#include <vector>
namespace blud {
enum class MessageRole { system, user, assistant, tool };
struct Message { MessageRole role{MessageRole::user}; std::string content; std::string name; std::string tool_call_id; };
struct ToolCall { std::string id; std::string name; std::string arguments; };
struct GenerationRequest { std::vector<Message> messages; unsigned max_tokens{1024}; double temperature{0.2}; };
struct GenerationResponse { std::string text; std::vector<ToolCall> tool_calls; bool finished{true}; };
struct AgentResponse { std::string text; std::vector<Message> transcript; unsigned steps{0}; };
}
