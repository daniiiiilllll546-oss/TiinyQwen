#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <memory>
#include <span>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace tiinyqwen {
// One outstanding operation per queue. Each PLE reader owns its own ring.
class DirectQueue {
    io_uring_params params_{};
    int fd_{-1};
    struct Unmap {
        size_t length;
        void operator()(std::byte *ptr) const { munmap(ptr, length); }
    };
    using Mapping = std::unique_ptr<std::byte, Unmap>;
    Mapping ring_, sqes_;

    Mapping map(size_t size, off_t offset) const {
        auto ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, offset);
        return {ptr == MAP_FAILED ? nullptr : static_cast<std::byte *>(ptr), Unmap{size}};
    }

    unsigned &word(unsigned offset) const { return *reinterpret_cast<unsigned *>(ring_.get() + offset); }

  public:
    bool setup() {
#ifdef SYS_io_uring_setup
        fd_ = static_cast<int>(syscall(SYS_io_uring_setup, 2U, &params_));
        if (fd_ == -1 || !(params_.features & IORING_FEAT_SINGLE_MMAP))
            return false;
        const size_t size = std::max(params_.sq_off.array + params_.sq_entries * sizeof(unsigned),
                                     params_.cq_off.cqes + params_.cq_entries * sizeof(io_uring_cqe));
        ring_ = map(size, IORING_OFF_SQ_RING);
        sqes_ = map(params_.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
        return ring_ && sqes_;
#else
        return false;
#endif
    }

    ~DirectQueue() {
        if (fd_ >= 0)
            close(fd_);
    }

    int transfer(int file, bool write, std::span<std::byte> bytes, size_t offset) {
        const auto &sq = params_.sq_off;
        const auto &cq = params_.cq_off;
        std::atomic_ref tail(word(sq.tail));
        unsigned pos = tail.load(std::memory_order_relaxed);
        unsigned index = pos & word(sq.ring_mask);
        io_uring_sqe &entry = reinterpret_cast<io_uring_sqe *>(sqes_.get())[index];
        entry = {};
        entry.opcode = write ? IORING_OP_WRITE : IORING_OP_READ;
        entry.fd = file;
        entry.off = offset;
        entry.addr = reinterpret_cast<uintptr_t>(bytes.data());
        entry.len = static_cast<unsigned>(bytes.size());
        word(sq.array + index * sizeof(unsigned)) = index;
        tail.store(pos + 1, std::memory_order_release);

        std::atomic_ref head(word(cq.head));
        unsigned item = head.load(std::memory_order_relaxed);
        while (item == std::atomic_ref(word(cq.tail)).load(std::memory_order_acquire)) {
            // An interrupt may happen after the kernel consumed the SQE.
            unsigned pending = pos + 1 - std::atomic_ref(word(sq.head)).load(std::memory_order_acquire);
            if (syscall(SYS_io_uring_enter, fd_, pending, 1U, IORING_ENTER_GETEVENTS, nullptr, 0) == -1 &&
                errno != EINTR)
                return -errno;
        }
        auto *completions = reinterpret_cast<io_uring_cqe *>(ring_.get() + cq.cqes);
        int result = completions[item & word(cq.ring_mask)].res;
        head.store(item + 1, std::memory_order_release);
        return result;
    }
};

} // namespace tiinyqwen
