#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct io_uring;

namespace extensa {

struct IoReadReq {
    uint32_t file_index{0};
    uint64_t file_offset{0};
    uint32_t nbytes{0};
    void* dst{nullptr};
};

// High-throughput asynchronous SSD reader built on Linux io_uring.
// Supports O_DIRECT (zero page-cache pollution on 30 GiB RAM laptops) via
// pre-allocated 4 KiB-aligned bounce slabs, or buffered io_uring reads.
class IoUringStore {
public:
    IoUringStore() = default;
    ~IoUringStore();

    IoUringStore(const IoUringStore&) = delete;
    IoUringStore& operator=(const IoUringStore&) = delete;

    bool init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io, std::string& err);
    void close();

    // Submit a batch of asynchronous reads (non-blocking) and wait for completion.
    bool read_batch(const IoReadReq* reqs, size_t count, std::string& err);

    bool direct_io() const { return direct_io_; }
    size_t file_count() const { return fds_.size(); }

private:
    static constexpr size_t kBlockAlign = 4096;
    static constexpr size_t kMaxBounceBytes = 16384;  // Fits any unaligned read up to 12 KiB

    io_uring* ring_{nullptr};
    std::vector<int> fds_;
    uint32_t queue_depth_{0};
    bool direct_io_{false};
    uint8_t* bounce_pool_{nullptr};
    size_t bounce_pool_bytes_{0};
};

}  // namespace extensa
