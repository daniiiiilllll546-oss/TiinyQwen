#include "tiinyqwen/state/gdn_rollback_ring.hpp"
namespace tiinyqwen {
GdnRollbackRing::Owner::~Owner() { (void)backend->free_buffer(arena); }
Result<GdnRollbackRing> GdnRollbackRing::create(DeviceBackend &b, const GdnRingConfig &c) {
    if (c.gdn_state_dtype != DType::FP32 && c.gdn_state_dtype != DType::BF16)
        return Error{ErrCode::InvalidArg, 0, "Invalid recurrent precision"};
    size_t bytes = 0;
    auto append = [&](std::initializer_list<size_t> factors) {
        size_t n = 1;
        for (auto f : factors) {
            if (!f || n > SIZE_MAX / f)
                return false;
            n *= f;
        }
        if (bytes > SIZE_MAX - n)
            return false;
        bytes += n;
        return true;
    };
    if (!append({c.num_gdn_layers, c.num_value_heads, c.head_dim, c.head_dim,
                 c.gdn_state_dtype == DType::FP32 ? 4u : 2u}) ||
        !append({c.num_gdn_layers, c.conv_channels, c.conv_history_len, 2}) ||
        (c.has_ple_conv && !append({c.ple_width, c.ple_history_len, 2})) ||
        bytes > SIZE_MAX / c.kNumSlots - 63)
        return Error{ErrCode::InvalidArg, 0, "Invalid slot dimensions"};
    GdnRollbackRing ring;
    ring.cfg_ = c;
    ring.slot_bytes_ = bytes;
    const auto stride = (bytes + 63) & ~size_t{63};
    auto arena = b.alloc_device_buffer(stride * c.kNumSlots);
    if (!arena.ok())
        return arena.error();
    ring.arena_ = arena.value();
    ring.owner_ = std::unique_ptr<Owner>(new Owner{&b, arena.value()});
    for (size_t i = 0; i < c.kNumSlots; i++) {
        auto slot = b.slice_buffer(arena.value(), stride * i, bytes);
        if (!slot.ok())
            return slot.error();
        ring.slots_[i] = slot.value();
    }
    auto zero = b.memset_device(ring.slots_[0], 0, bytes);
    if (!zero.ok())
        return zero.error();
    return ring;
}
Result<void> GdnRollbackRing::bind_for_verify(DeviceBackend &b, ModuleHandle m, uint32_t width) {
    if (!width || width >= cfg_.kNumSlots || &b != owner_->backend)
        return Error{ErrCode::InvalidArg, 0, "Invalid verify binding"};
    auto r = b.bind_dev_input(m, "state_in", step_buffer(0));
    if (!r.ok())
        return r;
    for (unsigned step = 1; step <= width; step++) {
        r = b.bind_dev_output(m, "state_out_" + std::to_string(step), step_buffer(step));
        if (!r.ok())
            return r;
    }
    return {};
}
void GdnRollbackRing::commit_accepted(uint32_t drafts) noexcept {
    if (drafts < 8)
        active_slot_ = (active_slot_ + 1 + drafts) % cfg_.kNumSlots;
}
Result<void> GdnRollbackRing::restore_device_into_slot0(DeviceBackend &b, BufferHandle src, StreamHandle s) {
    if (src.size < slot_bytes_ || &b != owner_->backend)
        return Error{ErrCode::InvalidArg, 0, "Invalid device checkpoint"};
    auto r = b.copy_d2d(slots_[0], 0, src, 0, slot_bytes_, s);
    if (r.ok() && s.id)
        r = b.sync_stream(s);
    if (r.ok())
        active_slot_ = 0;
    return r;
}
Result<void> GdnRollbackRing::restore_into_slot0(DeviceBackend &b, std::span<const std::byte> data,
                                                 StreamHandle s) {
    if (data.size() != slot_bytes_ || &b != owner_->backend)
        return Error{ErrCode::InvalidArg, 0, "Invalid checkpoint"};
    auto r = b.copy_h2d(slots_[0], 0, data, s);
    if (r.ok() && s.id)
        r = b.sync_stream(s);
    if (r.ok())
        active_slot_ = 0;
    return r;
}
Result<void> GdnRollbackRing::snapshot_active_slot(DeviceBackend &b, std::span<std::byte> data,
                                                   StreamHandle s) const {
    if (data.size() != slot_bytes_ || &b != owner_->backend)
        return Error{ErrCode::InvalidArg, 0, "Invalid snapshot"};
    auto r = b.copy_d2h(data, step_buffer(0), 0, s);
    if (r.ok() && s.id)
        return b.sync_stream(s);
    return r;
}
} // namespace tiinyqwen
