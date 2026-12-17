#include "tiinyqwen/backend/mock_cpu_backend.hpp"
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <unordered_map>
#include <unordered_set>

namespace tiinyqwen {
Result<void> mock_hc_forward(std::span<const float> residual, std::span<const float> weights,
                             std::span<const float> down, std::span<const float> inject,
                             std::span<const float> branch, std::span<const float> ple, std::span<float> out,
                             bool fold, bool round_fp16) {
    const size_t h = weights.size();
    if (!h || h != branch.size() || down.size() != 4 || inject.size() != 4 || residual.size() != 4 * h ||
        ple.size() != 4 * h || out.size() != 4 * h)
        return Error{ErrCode::InvalidArg, 0, "HC shape mismatch"};
    auto round = [round_fp16](float value) { return round_fp16 ? from_fp16(to_fp16(value)) : value; };
    const float a = fold ? 0.0625f : 1.f;
    float inv[4];
    for (size_t s = 0; s < 4; ++s) {
        float ss = 0;
        for (size_t j = 0; j < h; ++j) {
            float x = round(a * residual[s * h + j]);
            ss += x * x;
        }
        inv[s] = 1.f / std::sqrt(ss / static_cast<float>(h) + 1e-6f * a * a);
    }
    for (size_t j = 0; j < h; ++j) {
        float r[4], v = 0;
        for (size_t s = 0; s < 4; ++s) {
            r[s] = round(a * residual[s * h + j]);
            v += (0.25f * down[s]) * (r[s] * inv[s] * (1.f + weights[j]));
        }
        for (size_t s = 0; s < 4; ++s) {
            float x = ple[s * h + j];
            float silu = x / (1.f + std::exp(-x));
            out[s * h + j] = round(r[s] + (a * branch[j]) * v * (0.25f * inject[s]) + a * silu);
        }
    }
    return {};
}

namespace {
using Json = nlohmann::json;
Error bad(std::string msg) { return {ErrCode::InvalidArg, 0, std::move(msg)}; }
Error mismatch(std::string msg) { return {ErrCode::ModelMismatch, 0, std::move(msg)}; }
Error oom() { return {ErrCode::OutOfMemory, 0, "mock memory pool exhausted"}; }
constexpr size_t host_limit = (53ULL << 29) - 4096;
struct Unmap {
    size_t length;
    void operator()(std::byte *ptr) const { munmap(ptr, length); }
};
struct Allocation {
    std::unique_ptr<std::byte, Unmap> storage;
    std::byte *aligned;
    size_t bytes;
    bool device;
};

using Bindings = std::unordered_map<std::string, BufferHandle>;
struct Module {
    size_t vocab{}, hidden{};
    std::vector<float> embedding, recurrent, lm_head;
    std::vector<TensorDesc> inputs, outputs;
    Bindings in, out;
    std::unordered_set<std::string> dummy;
};

TensorDesc desc(std::string name, DType dt, size_t width, size_t rows = 1) {
    TensorDesc t;
    t.name = std::move(name);
    t.dtype = dt;
    t.shape[0] = static_cast<int64_t>(width);
    t.byte_size = 4 * rows * width;
    if (rows > 1) {
        t.ndim = 2;
        t.shape[1] = t.shape[0];
        t.shape[0] = static_cast<int64_t>(rows);
    }
    return t;
}

Result<Module> parse_module(std::string_view path) try {
    Module m;
    if (path != "mock:verify") {
        std::ifstream file{std::string(path)};
        if (!file)
            return Error{ErrCode::IoError, errno, "open mock JSON checkpoint"};
        auto json = Json::parse(file);
        if (json.at("kind") != "rnn" || !json.at("vocab").is_number_unsigned() ||
            !json.at("hidden").is_number_unsigned())
            return mismatch("expected a mock RNN checkpoint");
        m.vocab = json.at("vocab").get<size_t>();
        m.hidden = json.at("hidden").get<size_t>();
        if (!m.vocab || m.vocab > 248320 || !m.hidden || m.hidden > 10240)
            return mismatch("invalid mock RNN dimensions");
        for (auto [key, data] :
             {std::pair{"embedding", &m.embedding}, {"recurrent", &m.recurrent}, {"lm_head", &m.lm_head}}) {
            auto &arr = json.at(key);
            size_t rows = data == &m.recurrent ? m.hidden : m.vocab;
            if (!arr.is_array() || arr.size() != m.hidden * rows)
                return mismatch(std::string(key) + " shape mismatch");
            arr.get_to(*data);
            if (!std::all_of(data->begin(), data->end(), [](float x) { return std::isfinite(x); }))
                return mismatch("nonfinite mock RNN weights");
        }
        m.inputs.push_back(desc("tokens", DType::INT32, 8));
        m.outputs.push_back(desc("logits", DType::FP32, m.vocab, 8));
    }
    m.inputs.push_back(desc("state_in", DType::FP32, m.hidden));
    for (unsigned i = 1; i <= 8; ++i)
        m.outputs.push_back(desc("state_out_" + std::to_string(i), DType::FP32, m.hidden));
    return m;
} catch (const Json::exception &e) {
    return mismatch(e.what());
} catch (const std::bad_alloc &) {
    return oom();
}

class MockCpuBackend final : public DeviceBackend {
    mutable std::mutex mutex_;
    size_t total_, used_{}, mapped_{};
    uint64_t next_{1};
    std::unordered_map<uint64_t, Allocation> buffers_;
    std::unordered_set<uint64_t> streams_{0}, managers_{0};
    std::unordered_map<uint64_t, Module> modules_;

    Result<BufferHandle> allocate(size_t n, size_t alignment, bool device) {
        if (!n)
            return bad("empty buffer");
        if (!std::has_single_bit(alignment))
            return Error{ErrCode::AlignmentError, 0, "alignment must be a power of two"};
        alignment = std::max(size_t(64), alignment);
        // Linux maps start on a page boundary. Larger requests may require extra slack.
        size_t extra = alignment > 4096 ? alignment - 1 : 0;
        if ((device && n > total_ - used_) || extra > host_limit - mapped_ ||
            n > host_limit - mapped_ - extra)
            return oom();
        size_t bytes = n + extra;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            return oom();
        Allocation a{{static_cast<std::byte *>(p), Unmap{bytes}}, nullptr, n, device};
        size_t room = bytes;
        a.aligned = static_cast<std::byte *>(std::align(alignment, n, p, room));
        if (!a.aligned)
            return Error{ErrCode::AlignmentError, 0, "mmap alignment"};
        uint64_t id = next_++;
        buffers_.emplace(id, std::move(a));
        mapped_ += bytes;
        if (device)
            used_ += n;
        return BufferHandle{id, n, 0, device};
    }
    std::byte *resolve(BufferHandle h, size_t offset, size_t bytes, bool device = true) {
        auto it = buffers_.find(h.id);
        if (it == buffers_.end() || h.is_device != device || it->second.device != device || !h.size ||
            h.offset > it->second.bytes || h.size > it->second.bytes - h.offset || offset > h.size ||
            bytes > h.size - offset)
            return nullptr;
        return it->second.aligned + h.offset + offset;
    }
    Result<void> bind(ModuleHandle handle, std::string_view name, BufferHandle h, bool input) {
        std::scoped_lock lock(mutex_);
        auto it = modules_.find(handle.id);
        if (it == modules_.end() || !resolve(h, 0, h.size))
            return bad("invalid binding");
        auto &m = it->second;
        auto &descs = input ? m.inputs : m.outputs;
        auto pos = std::find_if(descs.begin(), descs.end(), [&](const auto &d) { return d.name == name; });
        if (pos == descs.end())
            return mismatch("unknown tensor " + std::string(name));
        if ((name == "tokens" && (h.size % 4 || h.size > 32)) || (name == "logits" && h.size < m.vocab * 4) ||
            (name != "tokens" && name != "logits" && h.size < pos->byte_size))
            return mismatch("invalid tensor size");
        (input ? m.in : m.out)[std::string(name)] = h;
        return {};
    }
    Result<void> run(Module &m) {
        for (auto &d : m.dummy)
            if (!m.in.contains(d))
                return bad("unbound dummy input " + d);
        auto state = m.in["state_in"];
        auto *src = resolve(state, 0, state.size);
        if (!src)
            return bad("missing recurrent state");
        std::array<int32_t, 8> ids{};
        std::byte *logits = nullptr;
        size_t b = 0;
        if (m.hidden) {
            auto tok = m.in["tokens"];
            b = tok.size / 4;
            auto *p = resolve(tok, 0, tok.size);
            logits = resolve(m.out["logits"], 0, b * m.vocab * 4);
            if (!p || !logits || !b || b > 8)
                return bad("missing tokens/logits");
            std::memcpy(ids.data(), p, tok.size);
            for (size_t i = 0; i < b; ++i)
                if (ids[i] < 0 || size_t(ids[i]) >= m.vocab)
                    return bad("token out of range");
        } else {
            while (b < 8 && m.out.contains("state_out_" + std::to_string(b + 1)))
                ++b;
            if (!b)
                return bad("no state outputs bound");
        }
        std::array<std::byte *, 8> dst{};
        for (size_t i = 0; i < b; ++i) {
            auto key = "state_out_" + std::to_string(i + 1);
            if (!m.out.contains(key) || !(dst[i] = resolve(m.out.at(key), 0, state.size)))
                return bad("missing " + key);
        }
        std::vector<float> x(m.hidden), y(m.hidden);
        if (m.hidden)
            std::memcpy(x.data(), src, 4 * m.hidden);
        auto dot = [&](const float *row, float v = 0.f) {
            for (size_t k = 0; k < m.hidden; ++k)
                v += row[k] * x[k];
            return v;
        };
        for (size_t i = 0; i < b; ++i) {
            std::memmove(dst[i], src, state.size);
            if (!m.hidden)
                continue;
            for (size_t j = 0; j < m.hidden; ++j)
                y[j] = std::tanh(dot(&m.recurrent[j * m.hidden], m.embedding[size_t(ids[i]) * m.hidden + j]));
            x.swap(y);
            std::memcpy(dst[i], x.data(), 4 * m.hidden);
            for (size_t j = 0; j < m.vocab; ++j) {
                float v = dot(&m.lm_head[j * m.hidden]);
                std::memcpy(logits + 4 * (i * m.vocab + j), &v, 4);
            }
        }
        return {};
    }

  public:
    explicit MockCpuBackend(size_t bytes) : total_(bytes) {}
    std::string_view backend_name() const noexcept override { return "MockCpuBackend"; }
    Result<void> init(int32_t id) override {
        if (id != 0 || !total_)
            return bad("mock requires device 0 with nonzero DDR");
        return enforce_host_limit();
    }
    Result<DeviceMemStats> query_mem_info(int32_t id) const override {
        std::scoped_lock lock(mutex_);
        if (id)
            return bad("invalid device");
        return DeviceMemStats{total_, used_, total_ - used_};
    }
    Result<StreamHandle> create_stream(int32_t id) override {
        std::scoped_lock lock(mutex_);
        if (id)
            return bad("invalid device");
        streams_.insert(next_);
        return StreamHandle{next_++};
    }
    Result<WeightMgrHandle> create_weight_manager(int32_t id) override {
        std::scoped_lock lock(mutex_);
        if (id)
            return bad("invalid device");
        managers_.insert(next_);
        return WeightMgrHandle{next_++};
    }
    Result<BufferHandle> alloc_device_buffer(size_t n, int32_t id) override {
        std::scoped_lock lock(mutex_);
        if (id)
            return bad("invalid device");
        return allocate(n, 64, true);
    }
    Result<BufferHandle> alloc_pinned_host_buffer(size_t n, size_t alignment) override {
        std::scoped_lock lock(mutex_);
        return allocate(n, alignment, false);
    }
    Result<void *> map_host_ptr(BufferHandle h) override {
        std::scoped_lock lock(mutex_);
        if (auto *p = resolve(h, 0, h.size, false))
            return static_cast<void *>(p);
        return bad("invalid host handle");
    }
    Result<BufferHandle> slice_buffer(BufferHandle h, size_t off, size_t n) override {
        std::scoped_lock lock(mutex_);
        if (!n || !resolve(h, off, n, h.is_device))
            return bad("invalid slice");
        return BufferHandle{h.id, n, h.offset + off, h.is_device};
    }
    Result<void> free_buffer(BufferHandle h) override {
        std::scoped_lock lock(mutex_);
        if (!resolve(h, 0, h.size, h.is_device) || h.offset || h.size != buffers_.at(h.id).bytes)
            return bad("only live allocation roots can be freed");
        mapped_ -= buffers_.at(h.id).storage.get_deleter().length;
        if (h.is_device)
            used_ -= h.size;
        buffers_.erase(h.id);
        return {};
    }
    Result<void> copy_h2d(BufferHandle h, size_t off, std::span<const std::byte> src,
                          StreamHandle s) override {
        std::scoped_lock lock(mutex_);
        auto *p = resolve(h, off, src.size());
        if (!p || !streams_.contains(s.id))
            return bad("invalid H2D copy");
        if (!src.empty())
            std::memcpy(p, src.data(), src.size());
        return {};
    }
    Result<void> copy_d2h(std::span<std::byte> dst, BufferHandle h, size_t off, StreamHandle s) override {
        std::scoped_lock lock(mutex_);
        auto *p = resolve(h, off, dst.size());
        if (!p || !streams_.contains(s.id))
            return bad("invalid D2H copy");
        if (!dst.empty())
            std::memcpy(dst.data(), p, dst.size());
        return {};
    }
    Result<void> copy_d2d(BufferHandle d, size_t doff, BufferHandle s, size_t soff, size_t n,
                          StreamHandle stream) override {
        std::scoped_lock lock(mutex_);
        auto *dst = resolve(d, doff, n);
        auto *src = resolve(s, soff, n);
        if (!src || !dst || !streams_.contains(stream.id))
            return bad("invalid D2D copy");
        std::memmove(dst, src, n);
        return {};
    }
    Result<void> memset_device(BufferHandle h, uint8_t v, size_t n) override {
        std::scoped_lock lock(mutex_);
        if (auto *p = resolve(h, 0, n)) {
            std::memset(p, v, n);
            return {};
        }
        return bad("invalid device memset");
    }
    Result<std::string> inspect_model_info_json(std::string_view path) const override {
        auto m = parse_module(path);
        if (!m.ok())
            return m.error();
        return Json{{"kind", m.value().hidden ? "rnn" : "verify"},
                    {"vocab", m.value().vocab},
                    {"hidden", m.value().hidden}}
            .dump();
    }
    Result<ModuleHandle> load_module(std::string_view path, const ModuleLoadOpts &opts) override {
        auto parsed = parse_module(path);
        if (!parsed.ok())
            return parsed.error();
        std::scoped_lock lock(mutex_);
        if (!managers_.contains(opts.weight_mgr.id))
            return bad("invalid weight manager");
        auto &m = parsed.value();
        for (auto &name : opts.dummy_input_tensors) {
            if (std::none_of(m.inputs.begin(), m.inputs.end(), [&](const auto &t) { return t.name == name; }))
                return mismatch("unknown dummy input " + name);
            m.dummy.insert(name);
        }
        modules_.emplace(next_, std::move(m));
        return ModuleHandle{next_++};
    }
    Result<std::vector<TensorDesc>> get_input_descs(ModuleHandle mod) const override {
        std::scoped_lock lock(mutex_);
        if (!modules_.contains(mod.id))
            return bad("invalid module");
        return modules_.at(mod.id).inputs;
    }
    Result<std::vector<TensorDesc>> get_output_descs(ModuleHandle mod) const override {
        std::scoped_lock lock(mutex_);
        if (!modules_.contains(mod.id))
            return bad("invalid module");
        return modules_.at(mod.id).outputs;
    }
    Result<BufferHandle> get_module_dev_input_buffer(ModuleHandle mod, std::string_view name) override {
        std::scoped_lock lock(mutex_);
        if (!modules_.contains(mod.id))
            return bad("invalid module");
        auto &m = modules_.at(mod.id);
        auto key = std::string(name);
        if (m.in.contains(key) && resolve(m.in.at(key), 0, 1))
            return m.in.at(key);
        if (m.dummy.contains(key))
            return bad("dummy input requires explicit binding");
        for (auto &d : m.inputs)
            if (d.name == name && d.byte_size) {
                auto h = allocate(d.byte_size, 64, true);
                if (h.ok())
                    m.in[key] = h.value();
                return h;
            }
        return bad("unknown or dynamic input");
    }
    Result<void> bind_dev_input(ModuleHandle mod, std::string_view n, BufferHandle h) override {
        return bind(mod, n, h, true);
    }
    Result<void> bind_dev_output(ModuleHandle mod, std::string_view n, BufferHandle h) override {
        return bind(mod, n, h, false);
    }
    Result<void> enqueue_run(ModuleHandle mod, StreamHandle s, uint32_t mask) override {
        std::scoped_lock lock(mutex_);
        if (!modules_.contains(mod.id) || !streams_.contains(s.id) || !mask || (mask & ~0x11u))
            return bad("invalid enqueue");
        return run(modules_.at(mod.id));
    }
    Result<bool> try_sync_stream(StreamHandle s) override {
        std::scoped_lock lock(mutex_);
        if (!streams_.contains(s.id))
            return bad("invalid stream");
        return true;
    }
    Result<void> sync_stream(StreamHandle s) override {
        auto status = try_sync_stream(s);
        if (!status.ok())
            return status.error();
        return {};
    }
};
} // namespace
std::unique_ptr<DeviceBackend> create_mock_cpu_backend(size_t bytes) {
    return std::make_unique<MockCpuBackend>(bytes);
}
} // namespace tiinyqwen
