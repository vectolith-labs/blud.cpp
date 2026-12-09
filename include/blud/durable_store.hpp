#pragma once
#include "blud/memory.hpp"
#include "blud/tasks.hpp"
#include <filesystem>
#include <mutex>
namespace blud {
// Durable local stores for a single-process runtime. Not intended for concurrent
// multi-process access to the same directory.
class FileMemoryStore final : public MemoryStore {
public:
 explicit FileMemoryStore(std::filesystem::path directory);
 Result<std::vector<Message>> load(const std::string& session_id) override;
 Result<void> append(const std::string& session_id, const Message& message) override;
 Result<void> clear(const std::string& session_id) override;
private:
 std::filesystem::path path_for(const std::string&) const;
 std::filesystem::path directory_;
 std::mutex mutex_;
};
class FileTaskStore final : public TaskStore {
public:
 explicit FileTaskStore(std::filesystem::path directory);
 Result<void> insert(Task task) override;
 Result<Task> get(const std::string& id) override;
 Result<void> transition(const std::string&, TaskState, TaskState) override;
 Result<void> complete(const std::string&, std::string output) override;
 Result<void> fail(const std::string&, std::string error) override;
private:
 std::filesystem::path path_for(const std::string&) const;
 std::filesystem::path directory_;
 std::mutex mutex_;
};
}
