#include "blud/inference/cpu_inference.hpp"
#include "blud/inference/gguf.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {
using blud::Message;
using blud::MessageRole;
using blud::GenerationRequest;
using blud::inference::BludCpuProvider;
using blud::inference::GgufFile;

volatile std::sig_atomic_t running = 1;
int listen_fd = -1;

void stop_server(int) {
    running = 0;
    if (listen_fd >= 0) {
        ::close(listen_fd);
        listen_fd = -1;
    }
}

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::unordered_map<std::string, JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;
    Storage value{nullptr};
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    bool parse(JsonValue& result, std::string& error) {
        skip_space();
        if (!parse_value(result, error)) return false;
        skip_space();
        if (position_ != input_.size()) return fail(error, "trailing data");
        return true;
    }

private:
    bool fail(std::string& error, std::string message) const {
        error = std::move(message) + " at offset " + std::to_string(position_);
        return false;
    }

    void skip_space() {
        while (position_ < input_.size() && (input_[position_] == ' ' || input_[position_] == '\n' ||
               input_[position_] == '\r' || input_[position_] == '\t')) ++position_;
    }

    bool parse_value(JsonValue& result, std::string& error) {
        skip_space();
        if (position_ == input_.size()) return fail(error, "expected value");
        const char c = input_[position_];
        if (c == 'n') return literal("null", JsonValue{nullptr}, result, error);
        if (c == 't') return literal("true", JsonValue{true}, result, error);
        if (c == 'f') return literal("false", JsonValue{false}, result, error);
        if (c == '"') { std::string value; if (!parse_string(value, error)) return false; result.value = std::move(value); return true; }
        if (c == '[') return parse_array(result, error);
        if (c == '{') return parse_object(result, error);
        return parse_number(result, error);
    }

    bool literal(std::string_view text, JsonValue value, JsonValue& result, std::string& error) {
        if (input_.substr(position_, text.size()) != text) return fail(error, "invalid literal");
        position_ += text.size(); result = std::move(value); return true;
    }

    bool parse_string(std::string& value, std::string& error) {
        if (position_ >= input_.size() || input_[position_++] != '"') return fail(error, "expected string");
        while (position_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[position_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail(error, "control character in string");
            if (c != '\\') { value.push_back(static_cast<char>(c)); continue; }
            if (position_ == input_.size()) return fail(error, "unfinished escape");
            const char escape = input_[position_++];
            switch (escape) {
            case '"': value.push_back('"'); break; case '\\': value.push_back('\\'); break;
            case '/': value.push_back('/'); break; case 'b': value.push_back('\b'); break;
            case 'f': value.push_back('\f'); break; case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break; case 't': value.push_back('\t'); break;
            case 'u': {
                if (position_ + 4 > input_.size()) return fail(error, "short unicode escape");
                unsigned code = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    const char digit = input_[position_++]; code <<= 4;
                    if (digit >= '0' && digit <= '9') code += static_cast<unsigned>(digit - '0');
                    else if (digit >= 'a' && digit <= 'f') code += static_cast<unsigned>(digit - 'a' + 10);
                    else if (digit >= 'A' && digit <= 'F') code += static_cast<unsigned>(digit - 'A' + 10);
                    else return fail(error, "invalid unicode escape");
                }
                if (code <= 0x7f) value.push_back(static_cast<char>(code));
                else if (code <= 0x7ff) { value.push_back(static_cast<char>(0xc0 | (code >> 6))); value.push_back(static_cast<char>(0x80 | (code & 0x3f))); }
                else { value.push_back(static_cast<char>(0xe0 | (code >> 12))); value.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f))); value.push_back(static_cast<char>(0x80 | (code & 0x3f))); }
                break;
            }
            default: return fail(error, "unknown escape");
            }
        }
        return fail(error, "unterminated string");
    }

    bool parse_array(JsonValue& result, std::string& error) {
        ++position_; JsonValue::Array array; skip_space();
        if (position_ < input_.size() && input_[position_] == ']') { ++position_; result.value = std::move(array); return true; }
        for (;;) {
            JsonValue item; if (!parse_value(item, error)) return false; array.push_back(std::move(item)); skip_space();
            if (position_ == input_.size()) return fail(error, "unterminated array");
            if (input_[position_] == ']') { ++position_; result.value = std::move(array); return true; }
            if (input_[position_++] != ',') return fail(error, "expected comma in array");
        }
    }

    bool parse_object(JsonValue& result, std::string& error) {
        ++position_; JsonValue::Object object; skip_space();
        if (position_ < input_.size() && input_[position_] == '}') { ++position_; result.value = std::move(object); return true; }
        for (;;) {
            std::string key; if (!parse_string(key, error)) return false; skip_space();
            if (position_ == input_.size() || input_[position_++] != ':') return fail(error, "expected colon in object");
            JsonValue value; if (!parse_value(value, error)) return false; object.emplace(std::move(key), std::move(value)); skip_space();
            if (position_ == input_.size()) return fail(error, "unterminated object");
            if (input_[position_] == '}') { ++position_; result.value = std::move(object); return true; }
            if (input_[position_++] != ',') return fail(error, "expected comma in object"); skip_space();
        }
    }

    bool parse_number(JsonValue& result, std::string& error) {
        const std::size_t start = position_;
        if (input_[position_] == '-') ++position_;
        while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
        if (position_ < input_.size() && input_[position_] == '.') { ++position_; while (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_]))) ++position_; }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) { ++position_; if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) ++position_; while (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_]))) ++position_; }
        if (start == position_) return fail(error, "expected value");
        char* end = nullptr; const std::string number(input_.substr(start, position_ - start)); const double value = std::strtod(number.c_str(), &end);
        if (end != number.c_str() + number.size() || !std::isfinite(value)) return fail(error, "invalid number"); result.value = value; return true;
    }

    std::string_view input_; std::size_t position_{0};
};

const JsonValue* member(const JsonValue& value, std::string_view key) {
    const auto* object = std::get_if<JsonValue::Object>(&value.value); if (!object) return nullptr;
    const auto found = object->find(std::string(key)); return found == object->end() ? nullptr : &found->second;
}

const std::string* string_value(const JsonValue* value) { return value ? std::get_if<std::string>(&value->value) : nullptr; }
const double* number_value(const JsonValue* value) { return value ? std::get_if<double>(&value->value) : nullptr; }
const bool* bool_value(const JsonValue* value) { return value ? std::get_if<bool>(&value->value) : nullptr; }

std::string json_quote(std::string_view value) {
    std::string output = "\"";
    for (const unsigned char c : value) {
        switch (c) { case '"': output += "\\\""; break; case '\\': output += "\\\\"; break; case '\b': output += "\\b"; break; case '\f': output += "\\f"; break; case '\n': output += "\\n"; break; case '\r': output += "\\r"; break; case '\t': output += "\\t"; break; default: if (c < 0x20) { const char* digits = "0123456789abcdef"; output += "\\u00"; output += digits[c >> 4]; output += digits[c & 15]; } else output.push_back(static_cast<char>(c)); }
    }
    output.push_back('"'); return output;
}

struct ChatRequest { std::string model; std::vector<Message> messages; unsigned max_tokens{128}; double temperature{0.7}; bool stream{false}; std::vector<std::string> stop; };

bool parse_chat_request(std::string_view body, ChatRequest& request, std::string& error) {
    JsonValue root; JsonParser parser(body); if (!parser.parse(root, error)) return false;
    if (!std::get_if<JsonValue::Object>(&root.value)) { error = "request body must be a JSON object"; return false; }
    if (const auto* model = string_value(member(root, "model"))) request.model = *model;
    const auto* messages = member(root, "messages"); const auto* array = messages ? std::get_if<JsonValue::Array>(&messages->value) : nullptr;
    if (!array || array->empty()) { error = "messages must be a non-empty array"; return false; }
    for (const auto& item : *array) {
        const auto* role = string_value(member(item, "role")); const auto* content = string_value(member(item, "content"));
        if (!role || !content) { error = "each message needs string role and content"; return false; }
        Message message; message.content = *content;
        if (*role == "system") message.role = MessageRole::system; else if (*role == "user") message.role = MessageRole::user; else if (*role == "assistant") message.role = MessageRole::assistant; else { error = "unsupported message role: " + *role; return false; }
        request.messages.push_back(std::move(message));
    }
    if (const auto* value = number_value(member(root, "max_tokens"))) { if (*value < 1 || *value > std::numeric_limits<unsigned>::max() || std::floor(*value) != *value) { error = "max_tokens must be a positive integer"; return false; } request.max_tokens = static_cast<unsigned>(*value); }
    if (const auto* value = number_value(member(root, "temperature"))) { if (!std::isfinite(*value) || *value < 0) { error = "temperature must be finite and non-negative"; return false; } request.temperature = *value; }
    if (const auto* value = bool_value(member(root, "stream"))) request.stream = *value;
    if (const auto* value = number_value(member(root, "n")); value && *value > 1) { error = "n greater than 1 is not supported"; return false; }
    if (const auto* value = member(root, "stop")) {
        if (const auto* one = string_value(value)) request.stop.push_back(*one);
        else if (const auto* many = std::get_if<JsonValue::Array>(&value->value)) { if (many->size() > 4) { error = "at most four stop sequences are supported"; return false; } for (const auto& item : *many) { const auto* text = string_value(&item); if (!text) { error = "stop entries must be strings"; return false; } request.stop.push_back(*text); } }
        else { error = "stop must be a string or array"; return false; }
    }
    return true;
}

std::string role_name(MessageRole role) { switch (role) { case MessageRole::system: return "system"; case MessageRole::assistant: return "assistant"; case MessageRole::tool: return "tool"; default: return "user"; } }

std::string build_prompt(const std::vector<Message>& messages, bool chatml) {
    // Template-from-metadata selection is a later change; this is the plain Qwen ChatML/role-prefix path.
    std::string prompt;
    for (const auto& message : messages) {
        if (chatml) prompt += "<|im_start|>" + role_name(message.role) + "\n" + message.content + "<|im_end|>\n";
        else prompt += role_name(message.role) + ":\n" + message.content + "\n";
    }
    return chatml ? prompt + "<|im_start|>assistant\n" : prompt + "assistant:\n";
}

bool has_chat_template(const std::filesystem::path& path) {
    auto model = GgufFile::open(path); if (!model) return false;
    const auto& metadata = model.value().metadata(); const auto found = metadata.find("tokenizer.chat_template");
    if (found == metadata.end()) return false; const auto* text = std::get_if<std::string>(&found->second); return text && !text->empty();
}

struct ServerConfig { std::filesystem::path model; std::string host{"127.0.0.1"}; std::uint16_t port{8080}; std::size_t context{2048}; std::size_t threads{0}; std::string model_name; std::shared_ptr<BludCpuProvider> provider; bool chatml{false}; };

struct HttpRequest { std::string method; std::string target; std::string body; };

bool send_all(int fd, std::string_view data) { std::size_t sent = 0; while (sent < data.size()) { const auto count = ::send(fd, data.data() + sent, data.size() - sent, 0); if (count <= 0) return false; sent += static_cast<std::size_t>(count); } return true; }

std::string lower(std::string value) { for (char& c : value) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a'); return value; }

bool receive_request(int fd, HttpRequest& result, std::string& error) {
    std::string data; char buffer[4096]; std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos && data.size() <= 16 * 1024 * 1024) { const auto count = ::recv(fd, buffer, sizeof(buffer), 0); if (count <= 0) { error = "connection closed while reading request"; return false; } data.append(buffer, static_cast<std::size_t>(count)); header_end = data.find("\r\n\r\n"); }
    if (header_end == std::string::npos) { error = "headers too large or incomplete"; return false; }
    const auto first_end = data.find("\r\n"); if (first_end == std::string::npos) { error = "invalid request line"; return false; }
    const auto first = data.substr(0, first_end); const auto first_space = first.find(' '); const auto second_space = first.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) { error = "invalid request line"; return false; }
    result.method = first.substr(0, first_space); result.target = first.substr(first_space + 1, second_space - first_space - 1);
    std::size_t content_length = 0; std::size_t line = first_end + 2;
    while (line < header_end) { const auto end = data.find("\r\n", line); if (end == std::string::npos) break; const auto colon = data.find(':', line); if (colon == std::string::npos || colon > end) { error = "invalid header"; return false; } const auto name = lower(data.substr(line, colon - line)); const auto value = data.substr(colon + 1, end - colon - 1); if (name == "content-length") { char* stop = nullptr; const auto parsed = std::strtoull(value.c_str(), &stop, 10); if (!stop || *stop != '\0' || parsed > 16 * 1024 * 1024) { error = "invalid content length"; return false; } content_length = static_cast<std::size_t>(parsed); } else if (name == "transfer-encoding" && lower(value) != "identity") { error = "chunked requests are not supported"; return false; } line = end + 2; }
    const auto body_start = header_end + 4; while (data.size() < body_start + content_length) { const auto count = ::recv(fd, buffer, sizeof(buffer), 0); if (count <= 0) { error = "connection closed while reading body"; return false; } data.append(buffer, static_cast<std::size_t>(count)); }
    result.body = data.substr(body_start, content_length); return true;
}

std::string error_json(std::string_view message) { return "{\"error\":{\"message\":" + json_quote(message) + ",\"type\":\"invalid_request_error\"}}"; }

void send_response(int fd, int status, std::string_view reason, std::string body) {
    const std::string headers = "HTTP/1.1 " + std::to_string(status) + " " + std::string(reason) + "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    send_all(fd, headers); send_all(fd, body);
}

std::string request_id() { static std::uint64_t sequence = 0; return "chatcmpl-blud-" + std::to_string(++sequence); }
std::int64_t now_seconds() { return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

void handle_chat(int fd, const ServerConfig& config, const HttpRequest& http) {
    ChatRequest request; std::string error; if (!parse_chat_request(http.body, request, error)) { send_response(fd, 400, "Bad Request", error_json(error)); return; }
    const std::string model = request.model.empty() ? config.model_name : request.model; GenerationRequest generation; generation.max_tokens = static_cast<unsigned>(std::min<std::size_t>(request.max_tokens, config.context)); generation.temperature = request.temperature; generation.stop_sequences = request.stop;
    if (config.chatml) generation.messages = request.messages;
    else { std::cerr << "blud-server: tokenizer.chat_template absent; using plain role-prefix fallback\n"; Message prompt; prompt.role = MessageRole::user; prompt.content = build_prompt(request.messages, false); generation.messages.push_back(std::move(prompt)); }
    const std::string id = request_id(); const auto created = now_seconds();
    if (request.stream) {
        const std::string headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n"; if (!send_all(fd, headers)) return;
        std::string previous; generation.on_partial = [&](std::string_view cumulative) { std::string delta; if (cumulative.size() >= previous.size() && cumulative.substr(0, previous.size()) == previous) delta = std::string(cumulative.substr(previous.size())); else delta = std::string(cumulative); previous = std::string(cumulative); if (delta.empty()) return; const std::string chunk = "data: {\"id\":" + json_quote(id) + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) + ",\"model\":" + json_quote(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_quote(delta) + "},\"finish_reason\":null}]}\n\n"; if (!send_all(fd, chunk)) throw std::runtime_error("client disconnected"); };
        auto response = config.provider->generate(generation); if (!response) { const std::string chunk = "data: {\"error\":\"generation failed\"}\n\n"; send_all(fd, chunk); return; }
        const std::string final = "data: {\"id\":" + json_quote(id) + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) + ",\"model\":" + json_quote(model) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"; send_all(fd, final); return;
    }
    auto response = config.provider->generate(generation); if (!response) { send_response(fd, 500, "Internal Server Error", error_json(response.error().message)); return; }
    const auto& generated = response.value(); const std::string body = "{\"id\":" + json_quote(id) + ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) + ",\"model\":" + json_quote(model) + ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + json_quote(generated.text) + "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":" + std::to_string(generated.generated_tokens) + ",\"total_tokens\":" + std::to_string(generated.generated_tokens) + "}}"; send_response(fd, 200, "OK", body);
}

void handle_connection(int fd, const ServerConfig& config) {
    HttpRequest request; std::string error; if (!receive_request(fd, request, error)) { send_response(fd, 400, "Bad Request", error_json(error)); return; }
    if (request.method == "GET" && request.target == "/health") { send_response(fd, 200, "OK", "{\"status\":\"ok\"}"); return; }
    if (request.method == "GET" && request.target == "/v1/models") { send_response(fd, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(config.model_name) + ",\"object\":\"model\",\"created\":0,\"owned_by\":\"vectolith-labs\"}]}"); return; }
    if (request.method == "POST" && request.target == "/v1/chat/completions") { handle_chat(fd, config, request); return; }
    send_response(fd, 404, "Not Found", error_json("route not found"));
}

void usage() { std::cerr << "usage: blud-server -m model.gguf [--host 127.0.0.1] [--port 8080] [-c 2048] [--threads N]\n"; }

} // namespace

int main(int argc, char** argv) {
    ServerConfig config;
    for (int i = 1; i < argc; ++i) { const std::string arg = argv[i]; auto next = [&](const char* name) -> std::optional<std::string> { if (i + 1 >= argc) { std::cerr << name << " needs a value\n"; return std::nullopt; } return std::string(argv[++i]); }; if (arg == "-m" || arg == "--model") { auto value = next("-m"); if (!value) return 2; config.model = *value; } else if (arg == "--host") { auto value = next("--host"); if (!value) return 2; config.host = *value; } else if (arg == "--port") { auto value = next("--port"); if (!value) return 2; config.port = static_cast<std::uint16_t>(std::stoul(*value)); } else if (arg == "-c") { auto value = next("-c"); if (!value) return 2; config.context = std::stoull(*value); } else if (arg == "--threads") { auto value = next("--threads"); if (!value) return 2; config.threads = std::stoull(*value); } else if (arg == "-h" || arg == "--help") { usage(); return 0; } else { std::cerr << "unknown option: " << arg << "\n"; usage(); return 2; } }
    if (config.model.empty() || config.context == 0) { usage(); return 2; }
    config.model_name = config.model.filename().string(); blud::inference::SamplingConfig sampling{}; sampling.cpu_threads = config.threads;
    auto provider = BludCpuProvider::load(config.model, sampling); if (!provider) { std::cerr << "model load failed [" << provider.error().code << "]: " << provider.error().message << "\n"; return 1; } config.provider = provider.value(); config.chatml = has_chat_template(config.model);
    listen_fd = ::socket(AF_INET, SOCK_STREAM, 0); if (listen_fd < 0) { std::cerr << "socket failed: " << std::strerror(errno) << "\n"; return 1; } int reuse = 1; ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)); sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(config.port); if (::inet_pton(AF_INET, config.host.c_str(), &address.sin_addr) != 1 || ::bind(listen_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0 || ::listen(listen_fd, 16) < 0) { std::cerr << "listen failed: " << std::strerror(errno) << "\n"; return 1; }
    std::signal(SIGINT, stop_server); std::signal(SIGTERM, stop_server); std::cout << "blud-server listening on http://" << config.host << ":" << config.port << "\n";
    while (running) { const int client = ::accept(listen_fd, nullptr, nullptr); if (client < 0) { if (!running) break; if (errno == EINTR) continue; std::cerr << "accept failed: " << std::strerror(errno) << "\n"; break; } try { handle_connection(client, config); } catch (const std::exception& exception) { std::cerr << "request failed: " << exception.what() << "\n"; } ::close(client); }
    if (listen_fd >= 0) ::close(listen_fd); return 0;
}

