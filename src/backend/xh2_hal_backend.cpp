#include "tiinyqwen/backend/xh2_hal_backend.hpp"
#include "tiinyqwen/core/topology.hpp"

#ifndef TIINY_HAVE_HOUMO
namespace tiinyqwen {
namespace {
class NoSdk final : public DeviceBackend {
    static Error unavailable() {
        return {ErrCode::HalError, 0,
                "TCIM unavailable in this build. Configure with -DTIINY_HOUMO=ON and the XH2 SDK"};
    }

  public:
    std::string_view backend_name() const noexcept override { return "Xh2HalBackend"; }
    Result<void> init(int32_t) override { return unavailable(); }
    Result<DeviceMemStats> query_mem_info(int32_t) const override { return unavailable(); }
    Result<StreamHandle> create_stream(int32_t) override { return unavailable(); }
    Result<WeightMgrHandle> create_weight_manager(int32_t) override { return unavailable(); }
    Result<BufferHandle> alloc_device_buffer(size_t, int32_t) override { return unavailable(); }
    Result<BufferHandle> alloc_pinned_host_buffer(size_t, size_t) override { return unavailable(); }
    Result<void *> map_host_ptr(BufferHandle) override { return unavailable(); }
    Result<BufferHandle> slice_buffer(BufferHandle, size_t, size_t) override { return unavailable(); }
    Result<void> free_buffer(BufferHandle) override { return unavailable(); }
    Result<void> copy_h2d(BufferHandle, size_t, std::span<const std::byte>, StreamHandle) override {
        return unavailable();
    }
    Result<void> copy_d2h(std::span<std::byte>, BufferHandle, size_t, StreamHandle) override {
        return unavailable();
    }
    Result<void> copy_d2d(BufferHandle, size_t, BufferHandle, size_t, size_t, StreamHandle) override {
        return unavailable();
    }
    Result<void> memset_device(BufferHandle, uint8_t, size_t) override { return unavailable(); }
    Result<std::string> inspect_model_info_json(std::string_view) const override { return unavailable(); }
    Result<ModuleHandle> load_module(std::string_view, const ModuleLoadOpts &) override {
        return unavailable();
    }
    Result<std::vector<TensorDesc>> get_input_descs(ModuleHandle) const override { return unavailable(); }
    Result<std::vector<TensorDesc>> get_output_descs(ModuleHandle) const override { return unavailable(); }
    Result<BufferHandle> get_module_dev_input_buffer(ModuleHandle, std::string_view) override {
        return unavailable();
    }
    Result<void> bind_dev_input(ModuleHandle, std::string_view, BufferHandle) override {
        return unavailable();
    }
    Result<void> bind_dev_output(ModuleHandle, std::string_view, BufferHandle) override {
        return unavailable();
    }
    Result<void> enqueue_run(ModuleHandle, StreamHandle, uint32_t) override { return unavailable(); }
    Result<bool> try_sync_stream(StreamHandle) override { return unavailable(); }
    Result<void> sync_stream(StreamHandle) override { return unavailable(); }
};
} // namespace
bool xh2_hal_compiled() noexcept { return false; }
std::unique_ptr<DeviceBackend> create_xh2_hal_backend() { return std::make_unique<NoSdk>(); }
} // namespace tiinyqwen
#else

#if __has_include(<tcim/tcim_runtime.h>)
#include <tcim/tcim_dev_ctrl.h>
#include <tcim/tcim_runtime.h>
#else
#include <tcim_dev_ctrl.h>
#include <tcim_runtime.h>
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstdlib>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sys/mman.h>

namespace tiinyqwen {
namespace {
using Status = tcim::Status;
using Buffer = tcim::Buffer;
using Module = tcim::Module;
using WeightManager = Module::WeightManager;
using Json = nlohmann::json;

Error hal_error(std::string msg, Status status = Status::OK) {
    auto code = status == Status::TIMEOUT ? ErrCode::Timeout : ErrCode::HalError;
    return {code, static_cast<int32_t>(status), std::move(msg)};
}
Error invalid(std::string msg) { return {ErrCode::InvalidArg, 0, std::move(msg)}; }
Result<void> check(Status s, std::string_view op) {
    if (s != Status::OK)
        return hal_error(std::string(op), s);
    return {};
}
std::string env(const char *key) {
    const auto *val = std::getenv(key);
    return val ? val : "";
}

// The v0.1.0 compiler headers and the board SDK must agree on these overloads.
static_assert(std::is_same_v<decltype(&Buffer::GetSubBuffer), Buffer (Buffer::*)(size_t, size_t) const>);
static_assert(std::is_same_v<decltype(&Module::Option::SetDummyTensors),
                             Module::Option &(Module::Option::*)(std::vector<std::string> &)>);

struct Unlock {
    size_t bytes{};
    void operator()(void *p) const noexcept { munlock(p, bytes); }
};
struct Storage {
    Buffer root;
    std::unique_ptr<void, Unlock> pinned;
    size_t bytes{};
};
class Xh2HalBackend final : public DeviceBackend {
    std::shared_ptr<std::atomic_bool> reset_ = std::make_shared<std::atomic_bool>(false);
    std::shared_ptr<tcim::dev_ctrl::HalDevice> hal_;
    tcim::dev_ctrl::ResetCallbackHandle pre_{}, post_{};
    mutable std::mutex lock_;
    uint64_t next_{1};
    std::map<uint64_t, tcim::Stream> streams_;
    std::map<uint64_t, WeightManager> weights_;
    std::map<uint64_t, Storage> buffers_;
    mutable std::map<uint64_t, Module> modules_;
    std::map<uint64_t, uint64_t> pending_; // module id -> stream id

    Result<void> ready(int id = 0) const {
        if (id || !hal_)
            return invalid("XH2 device 0 not initialized");
        if (*reset_)
            return Error{ErrCode::DeviceReset, 0, "M50 reset. Recreate backend and restore checkpoint"};
        return {};
    }
    Result<DeviceMemStats> memory() const {
        tcim::dev_ctrl::MemInfo mem{};
        auto st = hal_->GetMemInfo(0, &mem);
        if (st != Status::OK)
            return hal_error("GetMemInfo", st);
        return DeviceMemStats{size_t(mem.mem_total) << 20, size_t(mem.mem_used) << 20,
                              size_t(mem.mem_avail) << 20};
    }
    bool valid(BufferHandle h, size_t off, size_t n, bool device = true) const {
        auto it = buffers_.find(h.id);
        return it != buffers_.end() && h.size && h.is_device == device && bool(it->second.pinned) != device &&
               h.offset <= it->second.bytes && h.size <= it->second.bytes - h.offset && off <= h.size &&
               n <= h.size - off;
    }
    Result<Buffer> view(BufferHandle h, size_t off, size_t n) {
        if (!n || !valid(h, off, n))
            return invalid("invalid device buffer view");
        auto b = buffers_.at(h.id).root.GetSubBuffer(n, h.offset + off);
        if (b.GetInitStatus() != Status::OK || b.Size() != n)
            return hal_error("GetSubBuffer", b.GetInitStatus());
        return b;
    }
    Result<BufferHandle> track(Buffer b, size_t bytes) {
        if (b.GetInitStatus() != Status::OK || b.Size() < bytes)
            return hal_error("device buffer", b.GetInitStatus());
        uint64_t id = next_++;
        buffers_.emplace(id, Storage{b, {}, bytes});
        return BufferHandle{id, bytes, 0, true};
    }
    Result<void> sync(StreamHandle stream) {
        if (!streams_.contains(stream.id))
            return invalid("unknown stream");
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (it->second != stream.id) {
                ++it;
                continue;
            }
            auto st = modules_.at(it->first).Sync();
            if (st != Status::OK)
                return hal_error("Sync", st);
            it = pending_.erase(it);
        }
        return ready();
    }
    Result<std::vector<TensorDesc>> descriptors(ModuleHandle mod, bool input) const {
        if (!modules_.contains(mod.id))
            return invalid("unknown module");
        auto &m = modules_.at(mod.id);
        std::vector<TensorDesc> out;
        size_t count = input ? m.GetInputNum() : m.GetOutputNum();
        for (size_t i = 0; i < count; ++i) {
            TensorDesc t;
            t.name = input ? m.GetInputName(i) : m.GetOutputName(i);
            auto info = input ? m.GetInputInfo(t.name) : m.GetOutputInfo(t.name);
            auto shape = info.Shape();
            if (shape.size() > 6)
                return Error{ErrCode::ModelMismatch, 0, "unsupported tensor rank"};
            t.ndim = static_cast<uint8_t>(shape.size());
            std::copy(shape.begin(), shape.end(), t.shape.begin());
            t.byte_size = info.MemSize();
            using DT = tcim::DataType;
            switch (info.DataType()) {
            case DT::FLOAT32:
                t.dtype = DType::FP32;
                break;
            case DT::FLOAT16:
                t.dtype = DType::FP16;
                break;
            case DT::BFLOAT16:
                t.dtype = DType::BF16;
                break;
            case DT::INT8:
                t.dtype = DType::INT8;
                break;
            case DT::INT32:
                t.dtype = DType::INT32;
                break;
            case DT::UINT8:
                t.dtype = DType::UINT8;
                break;
            default:
                return Error{ErrCode::ModelMismatch, 0, "unsupported TCIM dtype for " + t.name};
            }
            out.push_back(std::move(t));
        }
        return out;
    }
    Result<void> bind(ModuleHandle mod, const std::string &name, BufferHandle h, bool input) {
        if (pending_.contains(mod.id))
            return invalid("module still running");
        auto descs = descriptors(mod, input);
        if (!descs.ok())
            return descs.error();
        for (auto &d : descs.value())
            if (d.name == name) {
                auto b = view(h, 0, d.byte_size);
                if (!b.ok())
                    return b.error();
                auto &m = modules_.at(mod.id);
                auto info = input ? m.GetInputInfo(name) : m.GetOutputInfo(name);
                tcim::Tensor t(info, b.value());
                if (t.GetInitStatus() != Status::OK)
                    return hal_error("tensor binding", t.GetInitStatus());
                return check(input ? m.SetDevInput(name, t) : m.SetDevOutput(name, t), "SetDevInput/Output");
            }
        return invalid("unknown tensor " + name);
    }

  public:
    std::string_view backend_name() const noexcept override { return "Xh2HalBackend"; }
    ~Xh2HalBackend() override {
        if (hal_) {
            hal_->UnregisterResetCallback(pre_);
            hal_->UnregisterResetCallback(post_);
        }
        if (!*reset_)
            for (auto &[id, stream] : streams_)
                (void)sync({id});
    }
    Result<void> init(int32_t id) override {
        std::scoped_lock guard(lock_);
        if (id != 0 || hal_)
            return invalid("M50 expects one initialization on device 0");
        if (auto r = enforce_host_limit(); !r.ok())
            return r;
        if (auto r = pin_control(0); !r.ok())
            return r;
        auto path = env("TCIM_RUNTIME_PATH");
        if (env("HOUMO_SDK_PATH") != houmo_sdk_root || path.empty() || env("TCIM_BACKEND") != backend_name())
            return hal_error("Check HOUMO_SDK_PATH=/data/houmo-drv-xh2_v1.4.1, TCIM_RUNTIME_PATH and "
                             "TCIM_BACKEND=Xh2HalBackend");
        auto ld = ":" + env("LD_LIBRARY_PATH") + ":";
        if (ld.find(":" + std::string(houmo_sdk_root) + "/hal/lib:") == std::string::npos ||
            ld.find(":" + path + "/lib:") == std::string::npos)
            return hal_error("LD_LIBRARY_PATH must include the HAL and TCIM library directories");
        auto hal = tcim::dev_ctrl::HalDeviceFactory::Create("Xh2HalBackend");
        if (!hal)
            return hal_error("HalDeviceFactory::Create");
        hal_ = std::move(hal);
        auto mem = memory();
        if (!mem.ok() || mem.value().total_bytes != m50_usable_ddr) {
            hal_.reset();
            return !mem.ok() ? mem.error() : hal_error("M50 DDR differs from 49024 MiB");
        }
        // Keep reset callbacks non-blocking. Invalidate all old handles until
        // the session owner recreates the backend and restores a checkpoint.
        auto invalidate = [flag = reset_](int) { flag->store(true); };
        pre_ = hal_->RegisterPreResetCallback(0, invalidate);
        post_ = hal_->RegisterPostResetCallback(0, invalidate);
        auto stream = streams_.try_emplace(0, true).first;
        return check(stream->second.GetInitStatus(), "default stream");
    }
#define XH2_READY(id)                                                                                        \
    std::scoped_lock guard(lock_);                                                                           \
    if (auto r = ready(id); !r.ok())                                                                         \
    return r.error()
    Result<DeviceMemStats> query_mem_info(int32_t id) const override {
        XH2_READY(id);
        return memory();
    }
    Result<StreamHandle> create_stream(int32_t id) override {
        XH2_READY(id);
        auto it = streams_.try_emplace(next_, true).first;
        auto st = it->second.GetInitStatus();
        if (st != Status::OK) {
            streams_.erase(it);
            return hal_error("Stream", st);
        }
        return StreamHandle{next_++};
    }
    Result<WeightMgrHandle> create_weight_manager(int32_t id) override {
        XH2_READY(id);
        auto wm = WeightManager::CreateWeightManager(id);
        if (wm.GetInitStatus() != Status::OK)
            return hal_error("CreateWeightManager", wm.GetInitStatus());
        weights_.emplace(next_, std::move(wm));
        return WeightMgrHandle{next_++};
    }
    Result<BufferHandle> alloc_device_buffer(size_t bytes, int32_t id) override {
        XH2_READY(id);
        if (!bytes)
            return invalid("empty device buffer");
        return track(Buffer::CreateDeviceBuffer(bytes, id, "Xh2HalBackend"), bytes);
    }
    Result<BufferHandle> alloc_pinned_host_buffer(size_t n, size_t align) override {
        XH2_READY(0);
        align = std::max(size_t(64), align);
        if (!std::has_single_bit(align) || !n || n > SIZE_MAX - align)
            return invalid("invalid host size/alignment");
        auto b = Buffer::CreateHostBuffer(n + align - 1);
        if (b.GetInitStatus() != Status::OK || !b.Data())
            return hal_error("CreateHostBuffer", b.GetInitStatus());
        size_t space = b.Size();
        void *p = b.Data();
        if (!std::align(align, n, p, space))
            return Error{ErrCode::AlignmentError, 0, "host alignment"};
        if (mlock(p, n))
            return Error{ErrCode::OutOfMemory, errno, "mlock failed, check RLIMIT_MEMLOCK"};
        std::unique_ptr<void, Unlock> pinned(p, Unlock{n});
        buffers_.emplace(next_, Storage{b, std::move(pinned), n});
        return BufferHandle{next_++, n, 0, false};
    }
    Result<void *> map_host_ptr(BufferHandle h) override {
        XH2_READY(0);
        if (!valid(h, 0, h.size, false))
            return invalid("invalid host view");
        return static_cast<void *>(static_cast<std::byte *>(buffers_.at(h.id).pinned.get()) + h.offset);
    }
    Result<BufferHandle> slice_buffer(BufferHandle h, size_t off, size_t n) override {
        XH2_READY(0);
        if (!n || !valid(h, off, n, h.is_device))
            return invalid("invalid buffer slice");
        return BufferHandle{h.id, n, h.offset + off, h.is_device};
    }
    Result<void> free_buffer(BufferHandle h) override {
        XH2_READY(0);
        if (!valid(h, 0, h.size, h.is_device) || h.offset || h.size != buffers_.at(h.id).bytes)
            return invalid("free requires a live root buffer");
        if (!pending_.empty())
            return invalid("synchronize before freeing buffers");
        buffers_.erase(h.id);
        return {};
    }
    Result<void> copy_h2d(BufferHandle h, size_t off, std::span<const std::byte> src,
                          StreamHandle s) override {
        XH2_READY(0);
        if (auto r = sync(s); !r.ok())
            return r;
        auto b = view(h, off, src.size());
        if (!b.ok())
            return b.error();
        return check(b.value().CopyFromHost(src.data(), src.size()), "CopyFromHost");
    }
    Result<void> copy_d2h(std::span<std::byte> dst, BufferHandle h, size_t off, StreamHandle s) override {
        XH2_READY(0);
        if (auto r = sync(s); !r.ok())
            return r;
        auto b = view(h, off, dst.size());
        if (!b.ok())
            return b.error();
        return check(b.value().CopyToHost(dst.data(), dst.size()), "CopyToHost");
    }
    Result<void> copy_d2d(BufferHandle dst, size_t doff, BufferHandle src, size_t soff, size_t n,
                          StreamHandle s) override {
        XH2_READY(0);
        if (auto r = sync(s); !r.ok())
            return r;
        auto d = view(dst, doff, n), b = view(src, soff, n);
        if (!d.ok())
            return d.error();
        if (!b.ok())
            return b.error();
        return check(b.value().CopyTo(d.value(), n), "CopyTo");
    }
    Result<void> memset_device(BufferHandle h, uint8_t value, size_t bytes) override {
        XH2_READY(0);
        auto b = view(h, 0, bytes);
        if (!b.ok())
            return b.error();
        return check(b.value().MemSet(value), "MemSet");
    }
    Result<std::string> inspect_model_info_json(std::string_view path) const override {
        XH2_READY(0);
        auto json = Module::LoadModelInfo(std::string(path));
        if (!Json::accept(json))
            return Error{ErrCode::ModelMismatch, 0, "Invalid model info JSON"};
        return json;
    }
    Result<ModuleHandle> load_module(std::string_view path, const ModuleLoadOpts &opts) override {
        XH2_READY(0);
        auto id = opts.weight_mgr.id;
        if (!id && !weights_.contains(0))
            weights_.emplace(0, WeightManager::CreateWeightManager(0));
        if (!weights_.contains(id))
            return invalid("unknown weight manager");
        Module::Option option(weights_.at(id));
        option.EnableHostLazyLoading(opts.host_lazy_loading);
        option.EnableIOLazyMode(opts.io_lazy_mode);
        auto names = opts.dummy_input_tensors;
        if (!names.empty())
            option.SetDummyTensors(names);
        auto &m = modules_[next_];
        auto st = m.LoadModel(std::string(path), option);
        if (st != Status::OK) {
            modules_.erase(next_);
            return hal_error("LoadModel", st);
        }
        return ModuleHandle{next_++};
    }
    Result<std::vector<TensorDesc>> get_input_descs(ModuleHandle mod) const override {
        XH2_READY(0);
        return descriptors(mod, true);
    }
    Result<std::vector<TensorDesc>> get_output_descs(ModuleHandle mod) const override {
        XH2_READY(0);
        return descriptors(mod, false);
    }
    Result<BufferHandle> get_module_dev_input_buffer(ModuleHandle mod, std::string_view name) override {
        XH2_READY(0);
        auto descs = descriptors(mod, true);
        if (!descs.ok())
            return descs.error();
        for (auto &d : descs.value())
            if (d.name == name) {
                auto t = modules_.at(mod.id).GetDevInput(d.name);
                if (t.GetInitStatus() != Status::OK)
                    return hal_error("GetDevInput", t.GetInitStatus());
                return track(t.Buffer(), d.byte_size);
            }
        return invalid("unknown module input");
    }
    Result<void> bind_dev_input(ModuleHandle mod, std::string_view name, BufferHandle h) override {
        XH2_READY(0);
        return bind(mod, std::string(name), h, true);
    }
    Result<void> bind_dev_output(ModuleHandle mod, std::string_view name, BufferHandle h) override {
        XH2_READY(0);
        return bind(mod, std::string(name), h, false);
    }
    Result<void> enqueue_run(ModuleHandle mod, StreamHandle stream, uint32_t mask) override {
        XH2_READY(0);
        if (mask != 0x11 || !modules_.contains(mod.id) || !streams_.contains(stream.id) ||
            pending_.contains(mod.id))
            return invalid("M50 requires both IPUs, a valid stream and an idle module");
        auto &m = modules_.at(mod.id);
        if (auto r = check(m.SetStream(streams_.at(stream.id)), "SetStream"); !r.ok())
            return r;
        Module::RunOption opts;
        opts.CoreMask(mask);
        if (auto r = check(m.Run(false, opts), "Run"); !r.ok())
            return r;
        pending_[mod.id] = stream.id;
        return {};
    }
    Result<bool> try_sync_stream(StreamHandle s) override {
        XH2_READY(0);
        if (!streams_.contains(s.id))
            return invalid("invalid stream");
        auto st = streams_.at(s.id).TrySync();
        if (st == Status::NOT_READY)
            return false;
        if (st != Status::OK)
            return hal_error("TrySync", st);
        std::erase_if(pending_, [&](auto &p) { return p.second == s.id; });
        return true;
    }
    Result<void> sync_stream(StreamHandle s) override {
        XH2_READY(0);
        return sync(s);
    }
#undef XH2_READY
};
} // namespace
bool xh2_hal_compiled() noexcept { return true; }
std::unique_ptr<DeviceBackend> create_xh2_hal_backend() { return std::make_unique<Xh2HalBackend>(); }
} // namespace tiinyqwen
#endif
