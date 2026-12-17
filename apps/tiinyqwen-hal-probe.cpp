#include "tiinyqwen/backend/xh2_hal_backend.hpp"
#include "tiinyqwen/core/topology.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <unordered_map>

namespace {
using namespace tiinyqwen;
namespace fs = std::filesystem;
using Json = nlohmann::json;

template <class T> T require(Result<T> r) {
    if (!r.ok())
        throw std::runtime_error(r.error().message + " (status " + std::to_string(r.error().vendor_status) +
                                 ")");
    if constexpr (!std::is_void_v<T>)
        return std::move(r.value());
}
void check_pci() {
    for (auto &d : fs::directory_iterator("/sys/bus/pci/devices")) {
        unsigned vendor{}, device{}, width{};
        double speed{};
        std::ifstream(d.path() / "vendor") >> std::hex >> vendor;
        std::ifstream(d.path() / "device") >> std::hex >> device;
        if (vendor != 0x1f6b || device != 0x0c00)
            continue;
        std::ifstream(d.path() / "current_link_speed") >> speed;
        std::ifstream(d.path() / "current_link_width") >> width;
        if (speed != 16 || width != 4)
            throw std::runtime_error("M50 PCIe link must be 16 GT/s x4");
        return;
    }
    throw std::runtime_error("M50 PCI 1f6b:0c00 not found");
}
void dma(DeviceBackend &d, StreamHandle s, bool mock) {
    size_t bytes = mock ? (4ULL << 20) : (64ULL << 20);
    const unsigned iters = mock ? 4 : 32;
    auto host = require(d.alloc_pinned_host_buffer(bytes));
    auto p = static_cast<std::byte *>(require(d.map_host_ptr(host)));
    if (reinterpret_cast<uintptr_t>(p) % 4096)
        throw std::runtime_error("bad host alignment");
    std::span data(p, bytes);
    auto root = require(d.alloc_device_buffer(bytes + 8192));
    auto view = require(d.slice_buffer(root, 4096, bytes));
    auto expected = [](size_t i) { return std::byte((i * 73 ^ (i >> 11)) & 255); };
    for (size_t i = 0; i < bytes; i++)
        data[i] = expected(i);
    require(d.memset_device(root, 0, root.size));
    require(d.copy_h2d(view, 0, data, s));
    auto pass = [&](bool h2d) {
        auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < iters; ++i) {
            if (h2d)
                require(d.copy_h2d(view, 0, data, s));
            else
                require(d.copy_d2h(data, view, 0, s));
        }
        require(d.sync_stream(s));
        return bytes * iters /
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 1e9;
    };
    double write = pass(true);
    std::fill(data.begin(), data.end(), std::byte{0});
    double read = pass(false);
    for (size_t i = 0; i < bytes; i++)
        if (data[i] != expected(i))
            throw std::runtime_error("round-trip data mismatch");
    std::array<std::byte, 4096> guard{};
    for (auto offset : {size_t(0), bytes + 4096}) {
        require(d.copy_d2h(guard, root, offset, s));
        if (std::any_of(guard.begin(), guard.end(), [](auto v) { return v != std::byte{}; }))
            throw std::runtime_error("DMA crossed sub-buffer boundary");
    }
    require(d.free_buffer(host));
    require(d.free_buffer(root));
    std::cout << d.backend_name() << " " << (mock ? "simulated memory copies" : "PCIe Gen4 x4 DMA") << " H2D "
              << write << " GB/s, D2H " << read << " GB/s\n";
}
std::vector<std::byte> read_exact(const fs::path &path, size_t n) {
    std::ifstream file(path, std::ios::binary);
    std::vector<std::byte> data(n);
    if (!file.read(reinterpret_cast<char *>(data.data()), n) || file.peek() != EOF)
        throw std::runtime_error("unexpected size for " + path.string());
    return data;
}
// Fixture files are raw TCIM tensors including any alignment padding.
// Manifest paths are relative to the manifest. Each phase has "inputs" and
// "outputs" maps from exact TCIM tensor names to llm_perf dumps. The top-level
// "dummy_inputs" list names decode cache inputs shared with prefill.
void compare(DeviceBackend &d, StreamHandle stream, const fs::path &manifest) {
    auto root = manifest.parent_path();
    auto fixture = Json::parse(std::ifstream(manifest));
    ModuleLoadOpts opts;
    opts.weight_mgr = require(d.create_weight_manager());
    auto shared = fixture.at("dummy_inputs").get<std::vector<std::string>>();
    if (shared.empty())
        throw std::runtime_error("missing shared cache inputs");
    std::unordered_map<std::string, BufferHandle> caches;
    for (std::string phase : {"prefill", "decode"}) {
        const auto &spec = fixture.at(phase);
        auto model = (root / spec.at("model").get<std::string>()).string();
        std::cout << require(d.inspect_model_info_json(model)) << "\n";
        if (phase == "decode")
            opts.dummy_input_tensors = shared;
        auto m = require(d.load_module(model, opts));
        for (auto &desc : require(d.get_input_descs(m))) {
            if (std::find(shared.begin(), shared.end(), desc.name) != shared.end()) {
                if (phase == "decode") {
                    auto h = require(d.slice_buffer(caches.at(desc.name), 0, desc.byte_size));
                    require(d.bind_dev_input(m, desc.name, h));
                    continue;
                }
                caches.emplace(desc.name, require(d.get_module_dev_input_buffer(m, desc.name)));
            }
            auto h = caches.contains(desc.name) ? caches.at(desc.name)
                                                : require(d.get_module_dev_input_buffer(m, desc.name));
            auto input =
                read_exact(root / spec.at("inputs").at(desc.name).get<std::string>(), desc.byte_size);
            require(d.copy_h2d(h, 0, input, stream));
        }
        if (caches.size() != shared.size())
            throw std::runtime_error("missing prefill cache tensor");
        std::unordered_map<std::string, BufferHandle> outputs;
        for (auto &desc : require(d.get_output_descs(m))) {
            auto h = spec.contains("aliases") && spec.at("aliases").contains(desc.name)
                         ? caches.at(spec.at("aliases").at(desc.name).get<std::string>())
                         : require(d.alloc_device_buffer(desc.byte_size));
            auto view = require(d.slice_buffer(h, 0, desc.byte_size));
            require(d.bind_dev_output(m, desc.name, view));
            outputs.emplace(desc.name, view);
        }
        require(d.enqueue_run(m, stream));
        require(d.sync_stream(stream));
        const auto &expected = spec.at("outputs");
        if (expected.empty())
            throw std::runtime_error("missing llm_perf reference");
        for (auto &[key, file] : expected.items()) {
            auto h = outputs.at(key);
            auto ref = read_exact(root / file.get<std::string>(), h.size);
            std::vector<std::byte> actual(h.size);
            require(d.copy_d2h(actual, h, 0, stream));
            if (actual != ref)
                throw std::runtime_error(phase + " mismatch in " + key);
        }
        std::cout << phase << " matched " << expected.size() << " llm_perf reference tensors\n";
    }
}
} // namespace
int main(int argc, char **argv) try {
    bool mock = false;
    std::vector<std::string> paths;
    std::string fixture;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "tiinyqwen-hal-probe [model.hmm ...] [--compare llm_perf.json] | --mock-dma\n"
                      << "For offline ModelScope downloads, run in postmo-modelzoo/models/llm/qwen3.5\n"
                      << "HOUMO_TARGET=xh2 python3 get_model.py --type hmm --source_type modelscope "
                         "--model_name qwen3.8 --model_size 27b\n"
                      << "HOUMO_TARGET=xh2 python3 get_model.py --type hmm --source_type modelscope "
                         "--model_name qwen3.6 --model_size 35b-a3b\n"
                      << "Pass the extracted prefill and decode .hmm files as positional arguments.\n"
                      << "Manifest has dummy_inputs and prefill/decode objects with model, inputs, outputs, "
                         "optional aliases.\n"
                      << "Use tensor-name to raw-file maps for inputs and outputs, and output to shared "
                         "input names for aliases.\n";
            return 0;
        }
        if (arg == "--mock-dma")
            mock = true;
        else if (arg == "--compare" && i + 1 < argc)
            fixture = argv[++i];
        else if (arg.starts_with("-"))
            throw std::runtime_error("invalid arguments, see --help");
        else
            paths.push_back(arg);
    }
    if (mock && (!paths.empty() || !fixture.empty()))
        throw std::runtime_error("--mock-dma cannot run hardware validation");
    require(enforce_host_limit());
    require(pin_control(0));
    auto d = mock ? create_mock_cpu_backend() : create_xh2_hal_backend();
    if (!mock && xh2_hal_compiled())
        check_pci();
    require(d->init());
    auto mem = require(d->query_mem_info());
    if (mem.total_bytes != m50_usable_ddr)
        throw std::runtime_error("expected 49024 MiB DDR");
    std::cout << d->backend_name() << " total " << (mem.total_bytes >> 20) << " MiB, free "
              << (mem.free_bytes >> 20) << " MiB\n";
    auto s = require(d->create_stream());
    dma(*d, s, mock);
    for (auto &path : paths)
        std::cout << require(d->inspect_model_info_json(path)) << "\n";
    if (!fixture.empty())
        compare(*d, s, fixture);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "HAL probe failed. " << e.what() << "\n";
    return 1;
}
