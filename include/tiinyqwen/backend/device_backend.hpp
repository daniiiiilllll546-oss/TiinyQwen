#pragma once
#include "tiinyqwen/core/status.hpp"

namespace tiinyqwen {

struct ModuleLoadOpts {
    WeightMgrHandle weight_mgr{};
    std::vector<std::string> dummy_input_tensors{};
    bool host_lazy_loading{true};
    bool io_lazy_mode{false};
};

struct DeviceMemStats {
    size_t total_bytes{0};
    size_t used_bytes{0};
    size_t free_bytes{0};
};

// Buffer handles borrow storage owned by this backend. Only release the original
// allocation. All slices and module bindings referring to it then become invalid.
class DeviceBackend {
  public:
    virtual ~DeviceBackend() = default;
    [[nodiscard]] virtual std::string_view backend_name() const noexcept = 0;
    virtual Result<void> init(int32_t device_id = 0) = 0;
    virtual Result<DeviceMemStats> query_mem_info(int32_t device_id = 0) const = 0;
    virtual Result<StreamHandle> create_stream(int32_t device_id = 0) = 0;
    virtual Result<WeightMgrHandle> create_weight_manager(int32_t device_id = 0) = 0;

    virtual Result<BufferHandle> alloc_device_buffer(size_t bytes, int32_t device_id = 0) = 0;
    virtual Result<BufferHandle> alloc_pinned_host_buffer(size_t bytes, size_t alignment = 4096) = 0;
    virtual Result<void *> map_host_ptr(BufferHandle host_buf) = 0;
    virtual Result<BufferHandle> slice_buffer(BufferHandle parent, size_t offset_bytes,
                                              size_t size_bytes) = 0;
    virtual Result<void> free_buffer(BufferHandle buf) = 0;

    virtual Result<void> copy_h2d(BufferHandle dst_dev, size_t dst_offset,
                                  std::span<const std::byte> src_host, StreamHandle stream = {}) = 0;
    virtual Result<void> copy_d2h(std::span<std::byte> dst_host, BufferHandle src_dev, size_t src_offset,
                                  StreamHandle stream = {}) = 0;
    virtual Result<void> copy_d2d(BufferHandle dst_dev, size_t dst_offset, BufferHandle src_dev,
                                  size_t src_offset, size_t bytes, StreamHandle stream = {}) = 0;
    virtual Result<void> memset_device(BufferHandle dst_dev, uint8_t value, size_t bytes) = 0;

    virtual Result<std::string> inspect_model_info_json(std::string_view hmm_path) const = 0;
    virtual Result<ModuleHandle> load_module(std::string_view hmm_path, const ModuleLoadOpts &opts) = 0;
    virtual Result<std::vector<TensorDesc>> get_input_descs(ModuleHandle mod) const = 0;
    virtual Result<std::vector<TensorDesc>> get_output_descs(ModuleHandle mod) const = 0;
    virtual Result<BufferHandle> get_module_dev_input_buffer(ModuleHandle mod, std::string_view name) = 0;
    virtual Result<void> bind_dev_input(ModuleHandle mod, std::string_view name, BufferHandle dev_buf) = 0;
    virtual Result<void> bind_dev_output(ModuleHandle mod, std::string_view name, BufferHandle dev_buf) = 0;

    virtual Result<void> enqueue_run(ModuleHandle mod, StreamHandle stream, uint32_t core_mask = 0x11) = 0;
    virtual Result<bool> try_sync_stream(StreamHandle stream) = 0;
    virtual Result<void> sync_stream(StreamHandle stream) = 0;
};

std::unique_ptr<DeviceBackend> create_mock_cpu_backend(size_t simulated_ddr_bytes = 51405389824ULL);
std::unique_ptr<DeviceBackend> create_xh2_hal_backend();

} // namespace tiinyqwen
