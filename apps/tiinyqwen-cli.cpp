#include "tiinyqwen/core/model_config.hpp"
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/spec/speculative_loop.hpp"
#include <charconv>
#include <iostream>
using namespace tiinyqwen;
namespace {
int fail(const Error &e) {
    std::cerr << e.message << " (" << e.vendor_status << ")\n";
    return 1;
}
void usage() {
    std::cout << "TiinyQwen v2.1 [--verify-mode=greedy|fly] [--fly-tau 0.05]\n"
              << "  --session bundle.json --prompt TEXT [--width 8] [--max-tokens 256]\n"
              << "  --tokenize tiktoken.model --prompt TEXT\n"
              << "  --plan qwen4_moe|qwen3_5|qwen4_exp [--draft-config config.json]\n"
              << "  --config target-config.json [--draft-config config.json]\n"
              << "  --model byte-demo.json --prompt 'What is TiinyQwen?' [--width 8] [--max-tokens 256]\n";
}
} // namespace
int main(int argc, char **argv) {
    std::string_view model, plan, config, drafter, session, tokenize;
    std::string prompt;
    VerifyPolicy policy;
    uint32_t width = 8, limit = 256;
    for (int i = 1; i < argc; ++i) {
        std::string_view flag = argv[i];
        if (flag == "--help") {
            usage();
            return 0;
        }
        auto eq=flag.find('=');
        if(eq!=flag.npos && policy.option(flag.substr(0,eq),flag.substr(eq+1)))continue;
        if (++i == argc) {
            usage();
            return 2;
        }
        std::string_view arg = argv[i];
        if(policy.option(flag,arg))continue;
        if (flag == "--session")
            session = arg;
        else if (flag == "--tokenize")
            tokenize = arg;
        else if (flag == "--plan")
            plan = arg;
        else if (flag == "--config")
            config = arg;
        else if (flag == "--draft-config")
            drafter = arg;
        else if (flag == "--model")
            model = arg;
        else if (flag == "--prompt")
            prompt = arg;
        else if (flag == "--width" || flag == "--max-tokens") {
            auto &out = flag == "--width" ? width : limit;
            auto [ptr, ec] = std::from_chars(arg.begin(), arg.end(), out);
            if (ec != std::errc{} || ptr != arg.end() || !out)
                return 2;
        } else {
            usage();
            return 2;
        }
    }
    auto cap = enforce_host_limit();
    if (!cap.ok())
        return fail(cap.error());
    if (!session.empty() || !tokenize.empty()) {
        if (prompt.empty() || !model.empty() || (!session.empty() && !tokenize.empty()))
            return 2;
        if (!tokenize.empty()) {
            auto pin = pin_compute(0);
            if (!pin.ok())
                return fail(pin.error());
            auto t = QwenTokenizer::load(tokenize);
            if (!t.ok())
                return fail(t.error());
            auto encoded = t.value().encode(prompt);
            if (!encoded.ok())
                return fail(encoded.error());
            bool first = true;
            std::string roundtrip;
            for (auto id : encoded.value()) {
                auto piece = t.value().decode(id);
                if (!piece.ok())
                    return fail(piece.error());
                roundtrip += piece.value();
                std::cout << (first ? "" : " ") << id;
                first = false;
            }
            std::cout << "\n";
            return prompt == roundtrip ? 0 : 1;
        }
        auto r = run_qwen_session(
            session, prompt, limit, 0, .95, 20,
            [](char c) {
                std::cout << c << std::flush;
                return bool(std::cout);
            },
            width,true,nullptr,UINT32_MAX,policy);
        if (!r.ok())
            return fail(r.error());
        std::cout << '\n';
        return 0;
    }
    if (!config.empty() || !plan.empty()) {
        auto cfg = config.empty() ? ModelConfig::for_type(plan) : ModelConfig::load(config);
        if (!cfg.ok())
            return fail(cfg.error());
        auto &m = cfg.value();
        const auto &g = m.ring;
        size_t bytes = size_t(g.num_gdn_layers) * (g.num_value_heads * g.head_dim * g.head_dim *
                                                       (g.gdn_state_dtype == DType::FP32 ? 4 : 2) +
                                                   2 * g.conv_channels * g.conv_history_len) +
                       (g.has_ple_conv ? 2 * g.ple_width * g.ple_history_len : 0);
        std::cout << m.type << " | deployment plan, no weights loaded\n"
                  << m.layers << " layers, " << m.dnpu_layers << " M50 + " << m.layers - m.dnpu_layers
                  << " CPU, " << m.streams << (m.streams == 1 ? " stream x " : " streams x ") << m.hidden_size
                  << ", GDN rollback arena " << 9 * bytes / 1048576. << " MiB\n";
        if (m.ple) {
            auto index = PleTableStore::create_index(*m.ple);
            if (!index.ok())
                return fail(index.error());
            std::cout << "PLE " << index.value().padded_total_rows() << " x " << m.ple->head_dim << ", QSA "
                      << m.qsa->num_qsa_layers << " layers, " << m.qsa->kPendingRawRingSlots
                      << " pending slots\n";
        }
        if (!drafter.empty()) {
            auto dc = load_drafter_config(drafter);
            if (!dc.ok())
                return fail(dc.error());
            std::cout << dc.value().arch << ", mask " << dc.value().mask_token_id
                      << ", B=" << dc.value().block_size << "\n";
        }
        return 0;
    }
    if (model.empty() || prompt.empty()) {
        usage();
        return 2;
    }
    auto pin = pin_compute(0);
    if (!pin.ok())
        return fail(pin.error());
    std::cerr << "Host demonstration | byte RNN | B=" << width << "\n";
    if (prompt.back() != '\n')
        prompt += '\n';
    auto r = run_byte_model(
        model, prompt, limit, 0, .95, 20,
        [](char c) {
            std::cout << c << std::flush;
            return bool(std::cout);
        },
        width,policy);
    if (!r.ok())
        return fail(r.error());
    std::cout << '\n';
}
