#pragma once
#include <atomic>
#include <memory>
namespace blud {
class CancellationToken {
public:
    CancellationToken() : flag_(std::make_shared<std::atomic_bool>(false)) {}
    void cancel() const noexcept { flag_->store(true, std::memory_order_relaxed); }
    [[nodiscard]] bool is_cancelled() const noexcept { return flag_->load(std::memory_order_relaxed); }
private:
    std::shared_ptr<std::atomic_bool> flag_;
};
}
