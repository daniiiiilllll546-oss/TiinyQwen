#include "tiinyqwen/state/gdn_rollback_ring.hpp"
#include <algorithm>
#include <cassert>
using namespace tiinyqwen;
int main() {
    auto d = create_mock_cpu_backend(4096);
    assert(d->init().ok());
    assert(!GdnRollbackRing::create(*d, {}).ok());
    auto s = d->create_stream().value();
    ModuleLoadOpts opts;
    opts.dummy_input_tensors = {"state_in"};
    auto m = d->load_module("mock:verify", opts);
    assert(m.ok());
    GdnRingConfig c;
    c.num_gdn_layers = c.num_value_heads = 1;
    c.head_dim = c.ple_width = c.conv_channels = 4;
    for (auto dtype : {DType::FP32, DType::BF16}) {
        c.gdn_state_dtype = dtype;
        auto created = GdnRollbackRing::create(*d, c);
        assert(created.ok());
        auto &ring = created.value();
        assert(ring.slot_byte_size() == (dtype == DType::FP32 ? 64 : 32) + 24 + 72);
        assert(!ring.bind_for_verify(*d, m.value(), 9).ok());
        std::vector<std::byte> bytes(ring.slot_byte_size(), std::byte{91}), out(bytes.size());
        for (unsigned i = 0; i < 9; i++)
            assert(ring.slot_buffer(i).offset % 64 == 0);
        assert(ring.restore_into_slot0(*d, bytes, s).ok());
        for (unsigned drafts : {0, 1, 3, 7, 7, 0, 2, 4, 5, 6}) {
            assert(ring.bind_for_verify(*d, m.value(), 8).ok());
            assert(d->enqueue_run(m.value(), s).ok() && d->sync_stream(s).ok());
            for (unsigned i = 1; i <= 8; i++) {
                assert(d->copy_d2h(out, ring.step_buffer(i), 0).ok() && bytes == out);
                assert(d->memset_device(ring.step_buffer(i), i, out.size()).ok());
            }
            auto chosen = ring.step_buffer(drafts + 1);
            ring.commit_accepted(drafts);
            assert(ring.step_buffer(0).offset == chosen.offset);
            std::fill(bytes.begin(), bytes.end(), std::byte(drafts + 1));
            assert(ring.snapshot_active_slot(*d, out, s).ok() && out == bytes);
        }
        assert(!ring.restore_into_slot0(*d, {}).ok());
        assert(ring.restore_into_slot0(*d, bytes).ok() && ring.active_slot() == 0);
    }
    assert(d->query_mem_info().value().used_bytes == 0);
    c.head_dim = UINT32_MAX;
    assert(!GdnRollbackRing::create(*d, c).ok());
}
