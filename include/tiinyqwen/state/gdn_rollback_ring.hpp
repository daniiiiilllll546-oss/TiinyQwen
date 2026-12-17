#pragma once
#include "tiinyqwen/backend/device_backend.hpp"

namespace tiinyqwen {
struct GdnRingConfig {
    uint32_t num_gdn_layers{30}, num_value_heads{32}, head_dim{128}, conv_channels{8192}, conv_history_len{3};
    bool has_ple_conv{true};
    uint32_t ple_width{8192}, ple_history_len{9};
    DType gdn_state_dtype{DType::FP32};
    static constexpr uint32_t kNumSlots = 9;
};

class GdnRollbackRing {
  public:
    // The device must outlive the ring. Slots contain recurrent matrices, conv history
    // and optional PLE history in that order. Histories use fp16.
    static Result<GdnRollbackRing> create(DeviceBackend &, const GdnRingConfig &);
    Result<void> bind_for_verify(DeviceBackend &, ModuleHandle, uint32_t block_width_B);
    void commit_accepted(uint32_t accepted_drafts) noexcept;
    Result<void> restore_device_into_slot0(DeviceBackend &, BufferHandle, StreamHandle = {});
    Result<void> restore_into_slot0(DeviceBackend &, std::span<const std::byte>, StreamHandle = {});
    Result<void> snapshot_active_slot(DeviceBackend &, std::span<std::byte>, StreamHandle = {}) const;

    [[nodiscard]] uint32_t active_slot() const noexcept { return active_slot_; }
    [[nodiscard]] size_t slot_byte_size() const noexcept { return slot_bytes_; }
    [[nodiscard]] BufferHandle slot_buffer(uint32_t slot_idx) const noexcept { return slots_[slot_idx]; }
    [[nodiscard]] BufferHandle step_buffer(unsigned step) const noexcept {
        return slots_[(active_slot_ + step) % slots_.size()];
    }

  private:
    struct Owner {
        DeviceBackend *backend;
        BufferHandle arena;
        ~Owner();
    };
    GdnRingConfig cfg_{};
    size_t slot_bytes_{};
    BufferHandle arena_{};
    std::unique_ptr<Owner> owner_;
    std::array<BufferHandle, GdnRingConfig::kNumSlots> slots_{};
    uint32_t active_slot_{0};
};
} // namespace tiinyqwen
