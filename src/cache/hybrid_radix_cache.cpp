#include "tiinyqwen/core/direct_queue.hpp"
#include "tiinyqwen/cache/hybrid_radix_cache.hpp"
#include "tiinyqwen/core/topology.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <map>
#include <system_error>
#include <thread>

#include <fcntl.h>
#include <linux/io_uring.h>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace tiinyqwen {
namespace {
constexpr size_t alignment = RadixCacheConfig::kOdirectAlign;
constexpr size_t block = RadixCacheConfig::kBlockTokens;
using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;
using Tokens = std::span<const int32_t>;
using Bytes = std::span<std::byte>;

Digest hash_bytes(std::span<const std::byte> bytes) {
    Digest digest;
    if (!SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), digest.data()))
        throw std::system_error(EIO, std::generic_category(), "checkpoint SHA-256");
    return digest;
}

Digest extend(const Digest &parent, Tokens tokens) {
    // All supported platforms use little-endian 32-bit token IDs. SHA-256
    // encodes the input length, distinguishing partial and complete blocks.
    static_assert(std::endian::native == std::endian::little);
    std::array<std::byte, sizeof(Digest) + block * sizeof(int32_t)> message;
    std::memcpy(message.data(), parent.data(), parent.size());
    std::memcpy(message.data() + parent.size(), tokens.data(), tokens.size_bytes());
    return hash_bytes({message.data(), parent.size() + tokens.size_bytes()});
}

Error io_error(std::string message, int code = errno) {
    return {ErrCode::IoError, code, std::move(message)};
}

struct DirectFile {
    int fd{-1};
    Digest checksum{};
    ~DirectFile() {
        if (fd >= 0)
            close(fd);
    }

    Result<void> create(const std::string &dir) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
            return io_error("cannot create checkpoint directory", ec.value());
        std::string path = dir + "/turn-XXXXXX";
        fd = mkostemp(path.data(), O_DIRECT | O_CLOEXEC);
        if (fd == -1)
            return io_error("cannot create O_DIRECT checkpoint");
        // The index is process-local. Anonymous files also disappear on crash.
        if (unlink(path.c_str()) != 0)
            return io_error("cannot unlink temporary checkpoint");
        int flags = fcntl(fd, F_GETFL);
        if (flags == -1 || !(flags & O_DIRECT))
            return io_error("O_DIRECT unavailable", EINVAL);
        return {};
    }

    Result<void> transfer(Bytes bytes, bool write, RadixCacheStats &stats) {
        if (reinterpret_cast<uintptr_t>(bytes.data()) % alignment || bytes.size() % alignment)
            return Error{ErrCode::AlignmentError, 0, "L3 requires 4 KiB aligned I/O"};
        if (write)
            checksum = hash_bytes(bytes);
        Result<void> result;
        std::jthread worker([&] {
            result = pin_control(0);
            if (!result.ok())
                return;
            DirectQueue queue;
            bool queued = queue.setup();
            if (queued)
                ++stats.io_uring_transfers;
            else
                ++stats.direct_fallback_transfers; // e.g. seccomp blocks io_uring_setup
            for (size_t pos = 0; pos < bytes.size();) {
                auto chunk = bytes.subspan(pos, std::min<size_t>(1U << 30, bytes.size() - pos));
                ssize_t n;
                if (queued)
                    n = queue.transfer(fd, write, chunk, pos);
                else {
                    n = write ? pwrite(fd, chunk.data(), chunk.size(), pos)
                              : pread(fd, chunk.data(), chunk.size(), pos);
                    if (n < 0)
                        n = -errno;
                }
                if (n == -EINTR)
                    continue;
                if (n <= 0 || n % alignment != 0) {
                    result = io_error("incomplete O_DIRECT checkpoint transfer", n < 0 ? -n : EIO);
                    return;
                }
                pos += static_cast<size_t>(n);
            }
        });
        worker.join();
        if (!result.ok())
            return result;
        if (!write && hash_bytes(bytes) != checksum)
            return io_error("L3 checksum mismatch", EIO);
        return {};
    }
};

struct Buffer {
    explicit Buffer(DeviceBackend &b) : backend(b) {}
    DeviceBackend &backend;
    BufferHandle handle{};
    Bytes mapped{};
    ~Buffer() {
        if (handle.id)
            (void)backend.free_buffer(handle);
    }

    Result<void> allocate(size_t size, bool device) {
        auto alloc =
            device ? backend.alloc_device_buffer(size) : backend.alloc_pinned_host_buffer(size, alignment);
        if (!alloc.ok())
            return alloc.error();
        handle = alloc.value();
        if (!device) {
            auto ptr = backend.map_host_ptr(handle);
            if (!ptr.ok())
                return ptr.error();
            mapped = {static_cast<std::byte *>(ptr.value()), size};
        }
        return {};
    }
};

enum class Tier { Device, Host, Disk };

struct Checkpoint {
    PrefixMatchResult resume{};
    size_t gdn{}, kv{}, residual{}, qsa{}, size{};
    uint64_t accessed{};
    // All complete block prefixes, excluding a possible partial final block.
    std::vector<Digest> path;
    std::unique_ptr<Buffer> buffer;
    std::unique_ptr<DirectFile> disk;
    Tier tier() const {
        if (disk)
            return Tier::Disk;
        return buffer->handle.is_device ? Tier::Device : Tier::Host;
    }
};

// The chain digest addresses the radix node directly. Reference counts let us
// prune complete paths when the last checkpoint under a branch is evicted.
struct Branch {
    size_t refs{};
    std::map<size_t, size_t> partial_lengths;
};

} // namespace

struct HybridRadixCache::Impl {
    DeviceBackend &backend;
    RadixCacheConfig cfg;
    RadixCacheStats usage{};
    uint64_t clock{};
    std::map<Digest, Branch> branches;
    using Records = std::map<Digest, Checkpoint>;
    Records records;
    std::vector<uint16_t> restored;

    Impl(DeviceBackend &b, const RadixCacheConfig &c) : backend(b), cfg(c) {}

    void index(const Checkpoint &cp, bool remove) {
        Digest parent{};
        for (const auto &next : cp.path) {
            auto &refs = branches[parent].refs;
            if (remove) {
                if (--refs == 0)
                    branches.erase(parent);
            } else
                ++refs;
            parent = next;
        }
        auto &leaf = branches[parent];
        if (size_t len = cp.resume.restored_ckpt_tokens % block) {
            auto &n = leaf.partial_lengths[len];
            if (remove) {
                if (--n == 0)
                    leaf.partial_lengths.erase(len);
            } else
                ++n;
        }
        if (remove) {
            if (--leaf.refs == 0)
                branches.erase(parent);
        } else
            ++leaf.refs;
    }

    Checkpoint *longest(Tokens tokens, uint32_t &matched) {
        Checkpoint *hit = nullptr;
        Digest parent{};
        for (size_t offset = 0;; offset += block) {
            auto node = branches.find(parent);
            if (node == branches.end())
                break;
            matched = static_cast<uint32_t>(offset);
            if (auto t = records.find(parent); t != records.end())
                hit = &t->second;
            auto remaining = tokens.subspan(offset);
            for (const auto &[len, count] : node->second.partial_lengths) {
                if (len > remaining.size())
                    break;
                auto t = records.find(extend(parent, remaining.first(len)));
                if (t != records.end()) {
                    hit = &t->second;
                    matched = static_cast<uint32_t>(offset + len);
                }
            }
            if (remaining.size() < block)
                break;
            parent = extend(parent, remaining.first(block));
        }
        return hit;
    }

    void account(const Checkpoint &cp, bool remove) {
        size_t &n = cp.tier() == Tier::Device ? usage.l1_checkpoints
                    : cp.tier() == Tier::Host ? usage.l2_pinned_bytes
                                              : usage.l3_bytes;
        size_t delta = cp.tier() == Tier::Device ? 1 : cp.size;
        if (remove)
            n -= delta;
        else
            n += delta;
    }

    void erase(Records::iterator it) {
        index(it->second, true);
        account(it->second, true);
        records.erase(it);
    }

    Result<Bytes> host_copy(Checkpoint &cp, Buffer &temporary) {
        if (cp.tier() == Tier::Host)
            return cp.buffer->mapped;
        auto r = temporary.allocate(cp.size, false);
        if (!r.ok())
            return r.error();
        if (cp.disk)
            r = cp.disk->transfer(temporary.mapped, false, usage);
        else {
            const size_t payload = cp.gdn + cp.kv + cp.residual + cp.qsa;
            r = backend.copy_d2h(temporary.mapped.first(payload), cp.buffer->handle, 0);
            std::fill(temporary.mapped.begin() + payload, temporary.mapped.end(), std::byte{});
        }
        if (!r.ok())
            return r.error();
        return temporary.mapped;
    }

    Result<std::unique_ptr<DirectFile>> persist(Bytes payload) {
        auto file = std::make_unique<DirectFile>();
        auto r = file->create(cfg.l3_nvme_dir);
        if (!r.ok())
            return r.error();
        r = file->transfer(payload, true, usage);
        if (!r.ok())
            return r.error();
        return file;
    }

    // Evict the least recently used entry in just this tier. A demotion
    // releases the old allocation only after the new copy is complete.
    Result<void> reserve(Tier tier, size_t size) {
        auto capacity = [&] {
            if (tier == Tier::Device)
                return usage.l1_checkpoints < cfg.l1_dnpu_max_checkpoints;
            if (tier == Tier::Host)
                return size <= cfg.l2_host_pinned_bytes - usage.l2_pinned_bytes;
            return size <= cfg.l3_nvme_quota_bytes - usage.l3_bytes;
        };
        while (!capacity()) {
            auto victim = records.end();
            for (auto it = records.begin(); it != records.end(); ++it) {
                if (it->second.tier() == tier &&
                    (victim == records.end() || victim->second.accessed > it->second.accessed))
                    victim = it;
            }
            if (victim == records.end())
                return Error{ErrCode::OutOfMemory, 0, "checkpoint exceeds cache quota"};
            auto &cp = victim->second;
            bool to_host = tier == Tier::Device && cp.size <= cfg.l2_host_pinned_bytes;
            if (tier == Tier::Disk || (!to_host && cp.size > cfg.l3_nvme_quota_bytes)) {
                erase(victim);
                continue;
            }
            auto room = reserve(to_host ? Tier::Host : Tier::Disk, cp.size);
            if (!room.ok())
                return room;
            auto temp = std::make_unique<Buffer>(backend);
            auto copy = host_copy(cp, *temp);
            if (!copy.ok())
                return copy.error();
            if (to_host) {
                account(cp, true);
                cp.buffer = std::move(temp);
            } else {
                auto saved = persist(copy.value());
                if (!saved.ok())
                    return saved.error();
                account(cp, true);
                cp.disk = std::move(saved.value());
                cp.buffer.reset();
            }
            account(cp, false);
        }
        return {};
    }

    Result<void> insert(DeviceBackend &b, Tokens tokens, const GdnRollbackRing &ring, BufferHandle kv,
                        std::span<const uint16_t> residual, const IndexShareQsaIndexer *qsa, int32_t anchor) {
        if (&b != &backend || tokens.empty() || tokens.size() > UINT32_MAX || !ring.slot_byte_size() ||
            (kv.size && !kv.is_device))
            return Error{ErrCode::InvalidArg, 0, "invalid checkpoint inputs"};
        auto state = qsa ? qsa->snapshot() : Result<std::vector<std::byte>>{std::vector<std::byte>{}};
        if (!state.ok())
            return state.error();
        Checkpoint cp;
        cp.resume.restored_ckpt_tokens = static_cast<uint32_t>(tokens.size());
        cp.resume.restored_anchor_token = anchor >= 0 ? anchor : tokens.back();
        cp.resume.restored_ple_prev2 = {tokens.size() > 1 ? tokens[tokens.size() - 2] : 248044,
                                        tokens.back()};
        cp.gdn = ring.slot_byte_size();
        cp.kv = kv.size;
        cp.residual = residual.size_bytes();
        cp.qsa = state.value().size();
        cp.size = alignment - 1;
        for (size_t part : {cp.gdn, cp.kv, cp.residual, cp.qsa}) {
            if (part > SIZE_MAX - cp.size)
                return Error{ErrCode::OutOfMemory, 0, "checkpoint size overflow"};
            cp.size += part;
        }
        cp.size &= ~(alignment - 1);
        Tier tier = cfg.l1_dnpu_max_checkpoints           ? Tier::Device
                    : cp.size <= cfg.l2_host_pinned_bytes ? Tier::Host
                                                          : Tier::Disk;
        if (tier == Tier::Disk && cp.size > cfg.l3_nvme_quota_bytes)
            return Error{ErrCode::OutOfMemory, 0, "checkpoint exceeds NVMe quota"};

        Digest key{};
        while (!tokens.empty()) {
            auto chunk = tokens.first(std::min(block, tokens.size()));
            key = extend(key, chunk);
            if (chunk.size() == block)
                cp.path.push_back(key);
            tokens = tokens.subspan(chunk.size());
        }

        // Replacing a key must not age out an unrelated branch when the
        // destination tier is full. Drop its old path before making room.
        if (auto old = records.find(key); old != records.end())
            erase(old);
        auto r = reserve(tier, cp.size);
        if (!r.ok())
            return r;
        cp.buffer = std::make_unique<Buffer>(backend);
        r = cp.buffer->allocate(cp.size, tier == Tier::Device);
        if (!r.ok() && tier == Tier::Device && r.error().code == ErrCode::OutOfMemory) {
            tier = cp.size <= cfg.l2_host_pinned_bytes ? Tier::Host : Tier::Disk;
            if (tier == Tier::Disk && cp.size > cfg.l3_nvme_quota_bytes)
                return r;
            r = reserve(tier, cp.size);
            if (!r.ok())
                return r;
            r = cp.buffer->allocate(cp.size, false);
        }
        if (!r.ok())
            return r;
        auto residual_bytes = std::as_bytes(residual);
        if (tier == Tier::Device) {
            auto dst = cp.buffer->handle;
            r = backend.copy_d2d(dst, 0, ring.step_buffer(0), 0, cp.gdn);
            if (r.ok() && cp.kv)
                r = backend.copy_d2d(dst, cp.gdn, kv, 0, cp.kv);
            if (r.ok() && cp.residual)
                r = backend.copy_h2d(dst, cp.gdn + cp.kv, residual_bytes);
            if (r.ok() && cp.qsa)
                r = backend.copy_h2d(dst, cp.gdn + cp.kv + cp.residual, state.value());
        } else {
            auto bytes = cp.buffer->mapped;
            r = ring.snapshot_active_slot(backend, bytes.first(cp.gdn));
            if (r.ok() && cp.kv)
                r = backend.copy_d2h(bytes.subspan(cp.gdn, cp.kv), kv, 0);
            auto end =
                std::copy(residual_bytes.begin(), residual_bytes.end(), bytes.begin() + cp.gdn + cp.kv);
            end = std::copy(state.value().begin(), state.value().end(), end);
            std::fill(end, bytes.end(), std::byte{});
        }
        if (!r.ok())
            return r;

        if (tier == Tier::Disk) {
            auto saved = persist(cp.buffer->mapped);
            if (!saved.ok())
                return saved.error();
            cp.disk = std::move(saved.value());
            cp.buffer.reset();
        }

        cp.accessed = ++clock;
        // Allocate all nodes before mutating reference counts. If the host
        // memory cap is reached an incomplete path must never become visible.
        try {
            branches.try_emplace(Digest{});
            for (const auto &digest : cp.path)
                branches.try_emplace(digest);
            if (size_t len = cp.resume.restored_ckpt_tokens % block)
                branches[cp.path.empty() ? Digest{} : cp.path.back()].partial_lengths.try_emplace(len, 0);
            auto &inserted = records.emplace(key, std::move(cp)).first->second;
            index(inserted, false);
            account(inserted, false);
        } catch (const std::bad_alloc &) {
            std::erase_if(branches, [](const auto &pair) { return !pair.second.refs; });
            for (auto &[digest, node] : branches)
                std::erase_if(node.partial_lengths, [](const auto &pair) { return !pair.second; });
            throw;
        }
        return {};
    }
};

HybridRadixCache::HybridRadixCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
HybridRadixCache::HybridRadixCache(HybridRadixCache &&) noexcept = default;
HybridRadixCache &HybridRadixCache::operator=(HybridRadixCache &&) noexcept = default;
HybridRadixCache::~HybridRadixCache() = default;

Result<HybridRadixCache> HybridRadixCache::create(DeviceBackend &b, const RadixCacheConfig &cfg) try {
    if ((!cfg.l1_dnpu_max_checkpoints && !cfg.l2_host_pinned_bytes && !cfg.l3_nvme_quota_bytes) ||
        (cfg.l3_nvme_quota_bytes && cfg.l3_nvme_dir.empty()))
        return Error{ErrCode::InvalidArg, 0, "invalid cache configuration"};
    return HybridRadixCache(std::make_unique<Impl>(b, cfg));
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "creating radix cache"};
}

Result<void> HybridRadixCache::insert_turn_checkpoint(DeviceBackend &b, Tokens tokens,
                                                      const GdnRollbackRing &ring, BufferHandle kv,
                                                      std::span<const uint16_t> residual) try {
    return impl_->insert(b, tokens, ring, kv, residual, nullptr, -1);
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "inserting checkpoint"};
} catch (const std::system_error &e) {
    return io_error(e.what(), e.code().value());
}

Result<void> HybridRadixCache::insert_turn_checkpoint(DeviceBackend &b, Tokens tokens,
                                                      const GdnRollbackRing &ring, BufferHandle kv,
                                                      std::span<const uint16_t> residual,
                                                      const IndexShareQsaIndexer &qsa,
                                                      int32_t next_anchor) try {
    return impl_->insert(b, tokens, ring, kv, residual, &qsa, next_anchor);
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "inserting QSA checkpoint"};
} catch (const std::system_error &e) {
    return io_error(e.what(), e.code().value());
}

Result<PrefixMatchResult> HybridRadixCache::match_and_restore(DeviceBackend &b, Tokens tokens,
                                                              GdnRollbackRing &ring,
                                                              IndexShareQsaIndexer &qsa, BufferHandle kv,
                                                              StreamHandle stream) try {
    if (&b != &impl_->backend || tokens.size() > UINT32_MAX || (kv.size && !kv.is_device))
        return Error{ErrCode::InvalidArg, 0, "invalid restore inputs"};
    impl_->restored.clear();
    PrefixMatchResult resume;
    auto *hit = impl_->longest(tokens, resume.matched_kv_tokens);
    if (!hit)
        return resume;
    if (kv.size != hit->kv || ring.slot_byte_size() != hit->gdn)
        return Error{ErrCode::ModelMismatch, 0, "checkpoint GDN or draft KV size mismatch"};

    Buffer temp(b);
    Bytes bytes;
    std::vector<std::byte> metadata;
    Bytes tail;
    auto offset = hit->gdn + hit->kv;
    bool device = hit->tier() == Tier::Device;
    if (device) {
        metadata.resize(hit->residual + hit->qsa);
        tail = metadata;
        if (!tail.empty()) {
            auto r = b.copy_d2h(tail, hit->buffer->handle, offset, stream);
            if (r.ok() && stream.id)
                r = b.sync_stream(stream);
            if (!r.ok())
                return r.error();
        }
    } else {
        auto host = impl_->host_copy(*hit, temp);
        if (!host.ok())
            return host.error();
        bytes = host.value();
        tail = bytes.subspan(offset, hit->residual + hit->qsa);
    }

    std::vector<uint16_t> restored(hit->residual / sizeof(uint16_t));
    if (hit->residual)
        std::memcpy(restored.data(), tail.data(), hit->residual);
    if (hit->qsa) {
        auto r = qsa.restore(tail.last(hit->qsa));
        if (!r.ok())
            return r.error();
    } else
        qsa.reset();

    auto r = device ? ring.restore_device_into_slot0(b, hit->buffer->handle, stream)
                    : ring.restore_into_slot0(b, bytes.first(hit->gdn), stream);
    if (!r.ok())
        return r.error();
    if (hit->kv) {
        r = device ? b.copy_d2d(kv, 0, hit->buffer->handle, hit->gdn, hit->kv, stream)
                   : b.copy_h2d(kv, 0, bytes.subspan(hit->gdn, hit->kv), stream);
        if (r.ok() && stream.id)
            r = b.sync_stream(stream);
        if (!r.ok())
            return r.error();
    }
    impl_->restored = std::move(restored);
    hit->accessed = ++impl_->clock;
    hit->resume.matched_kv_tokens = resume.matched_kv_tokens;
    return hit->resume;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "restoring checkpoint"};
} catch (const std::system_error &e) {
    return io_error(e.what(), e.code().value());
}

std::span<const uint16_t> HybridRadixCache::restored_anchor_wide_residual_bf16() const noexcept {
    return impl_->restored;
}

RadixCacheStats HybridRadixCache::stats() const noexcept {
    return impl_->usage;
}

} // namespace tiinyqwen
