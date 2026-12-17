#include "../src/server/reasoning.hpp"
#include <chrono>
#include <csignal>
#include <deque>
#include <poll.h>
#include <fcntl.h>
#include <cstdlib>
#include <utility>
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/spec/speculative_loop.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace tiinyqwen;
using Json = nlohmann::json;
using View = std::string_view;

struct Options {
    VerifyPolicy policy;
    bool xh2{};
    std::string model, host{"127.0.0.1"};
    unsigned port{8080}, limit{32768}, max_queue{16};
};

struct ClientGone {};
void write_all(int fd, View bytes) {
    while (!bytes.empty()) {
        auto n = send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw ClientGone{};
        bytes.remove_prefix(n);
    }
}
std::string encode(const Json &value) {
    // Replace malformed byte-model output, never split a valid UTF-8 sequence.
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}
void reply(int fd, View status, const Json &value, std::string headers = {}) {
    auto body = encode(value);
    write_all(fd, "HTTP/1.1 " + std::string(status) + "\r\n" + headers +
                      "Connection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
}
unsigned number(View s) {
    unsigned n = 0;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (error != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument("Invalid unsigned integer");
    return n;
}
struct Request {
    uint64_t prefix{};
    bool hit{};
    long long wait_ms{};
    bool anthropic{}, stream{}, hide_thinking{};
    std::string model, prompt;
    float temperature{}, top_p{};
    unsigned max_tokens{}, top_k{}, thinking_limit{};
};

// One request per connection. Never interpret a chunked body as Content-Length.
struct Incomplete {};
std::optional<Request> parse_request(int fd, const Options &opts, const std::string &input, size_t &needed) {
    auto split = input.find("\r\n\r\n");
    if (split == std::string::npos && input.size() < 16384)
        throw Incomplete{};
    if (split >= 16384)
        throw std::invalid_argument("Headers too large");
    Request req;
    const auto line_end = input.find("\r\n");
    View line(input.data(), line_end);
    if (line == "POST /v1/messages HTTP/1.1")
        req.anthropic = true;
    else if (line != "POST /v1/chat/completions HTTP/1.1") {
        reply(fd, "404 Not Found", {{"error", "Expected POST /v1/chat/completions or /v1/messages"}});
        return std::nullopt;
    }
    std::optional<unsigned> length;
    for (size_t i = line_end + 2; i < split;) {
        const auto end = input.find("\r\n", i);
        const auto colon = input.find(':', i);
        if (colon >= end)
            throw std::invalid_argument("Malformed header");
        auto key = input.substr(i, colon - i);
        for (auto &ch : key)
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (key == "transfer-encoding")
            throw std::invalid_argument("Unsupported transfer encoding");
        if (key == "content-length") {
            if (length)
                throw std::invalid_argument("Duplicate length");
            View value(input.data() + colon + 1, end - colon - 1);
            while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
                value.remove_prefix(1);
            length = number(value);
        }
        i = end + 2;
    }
    if (!length || *length > 1024 * 1024)
        throw std::invalid_argument("Expected body up to 1 MiB");
    needed = split + 4 + *length;
    if (input.size() < needed)
        throw Incomplete{};
    auto body = Json::parse(input.substr(split + 4, *length));
    req.stream = body.value("stream", false);
    req.model = body.value("model", opts.xh2 ? "tiinyqwen-xh2" : "tiinyqwen-byte");
    req.temperature = body.value("temperature", 0.0f);
    req.top_p = body.value("top_p", 0.95f);
    auto count = [&](const Json &object, const char *key, unsigned fallback) {
        if (!object.contains(key))
            return fallback;
        if (!object.at(key).is_number_unsigned())
            throw std::invalid_argument(key);
        return number(object.at(key).dump());
    };
    req.top_k = count(body, "top_k", 20);
    req.max_tokens = count(body, "max_completion_tokens", count(body, "max_tokens", opts.limit));
    if (!req.max_tokens || req.max_tokens > 262144 || !std::isfinite(req.temperature) ||
        req.temperature < 0 || !(req.top_p > 0 && req.top_p <= 1))
        throw std::invalid_argument("Invalid generation limit or sampling options");

    // The byte model has no reasoning control tokens. Apply effort to the number
    // of bytes inside <think> and always count those bytes toward max_tokens.
    req.thinking_limit = req.max_tokens;
    const std::string effort = normalize_effort(body.value("reasoning_effort", Json("high")));
    if (effort == "none")
        req.hide_thinking = true;
    else if (effort == "minimal")
        req.thinking_limit = 512;
    else if (effort == "low")
        req.thinking_limit = 2048;
    else if (effort == "medium")
        req.thinking_limit = 8192;
    else if (effort != "high" && effort != "xhigh")
        throw std::invalid_argument("Unsupported reasoning_effort");
    if (body.contains("thinking")) {
        const auto &thinking = body.at("thinking");
        req.hide_thinking = thinking.value("type", "enabled") == "disabled";
        req.thinking_limit = count(thinking, "budget_tokens", req.thinking_limit);
    }

    // The demonstration checkpoint was trained on a single question and newline.
    const auto &messages = body.at("messages");
    if (!messages.is_array())
        throw std::invalid_argument("Expected messages array");
    // JSON object keys are ordered by nlohmann::json. Keep tool order and
    // normalize the two APIs' leading system messages to a common sequence.
    Json system = Json::array();
    if (body.contains("system"))
        system.push_back(body.at("system"));
    size_t first = 0;
    while (first < messages.size() && messages[first].at("role") == "system")
        system.push_back(messages[first++].at("content"));
    auto prefix = first < messages.size() ? messages[first].dump() : std::string{};
    auto canonical = Json::array({system, body.value("tools", Json::array())}).dump();
    canonical.append(prefix, 0, 256);
    req.prefix = 14695981039346656037ULL;
    for (unsigned char c : canonical)
        req.prefix = (req.prefix ^ c) * 1099511628211ULL;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->at("role") != "user")
            continue;
        const auto &content = it->at("content");
        if (content.is_string())
            req.prompt = content.get<std::string>();
        else if (content.is_array()) {
            for (const auto &block : content) {
                if (block.at("type") != "text")
                    throw std::invalid_argument("Expected text blocks");
                req.prompt += block.at("text").get<std::string>();
            }
        }
        break;
    }
    if (req.prompt.empty() || req.prompt.size() >= 262144)
        throw std::invalid_argument("Expected a non-empty user message under 262144 bytes");
    if (!opts.xh2 && req.prompt.back() != '\n')
        req.prompt.push_back('\n');
    return req;
}

class Response {
    int fd;
    const Request &req;
    const SessionUsage *usage;
    size_t input_tokens() const { return usage ? usage->prompt_tokens : req.prompt.size(); }
    std::string id;
    std::time_t created{std::time(nullptr)};
    bool started{};
    int active{-1};
    Json blocks = Json::array(), calls = Json::array();
    std::string answer, thoughts;

    void event(const Json &obj) {
        if (req.anthropic)
            write_all(fd, "event: " + obj.at("type").get<std::string>() + "\n");
        write_all(fd, "data: " + encode(obj) + "\n\n");
    }
    Json openai(const Json &payload, Json reason, bool streaming) const {
        Json choice{{"index", 0}, {streaming ? "delta" : "message", payload}, {"finish_reason", reason}};
        return {{"id", id},
                {"object", streaming ? "chat.completion.chunk" : "chat.completion"},
                {"created", created},
                {"model", req.model},
                {"choices", Json::array({choice})}};
    }
    Json anthropic(Json reason, unsigned used) const {
        return {{"id", id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", req.model},
                {"content", blocks},
                {"stop_reason", reason},
                {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", input_tokens()}, {"output_tokens", used}}}};
    }
    void start() {
        if (started || !req.stream)
            return;
        started = true;
        write_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                      "Cache-Control: no-cache\r\nConnection: close\r\nX-Tiiny-Prefix-Hit: " +
                          std::to_string(req.hit) +
                          "\r\nX-Tiiny-Queue-Wait-Ms: " + std::to_string(req.wait_ms) + "\r\n\r\n");
        if (req.anthropic)
            event({{"type", "message_start"}, {"message", anthropic(nullptr, 0)}});
        else
            event(openai({{"role", "assistant"}}, nullptr, true));
    }
    void close_block() {
        if (active >= 0 && req.stream)
            event({{"type", "content_block_stop"}, {"index", active}});
        active = -1;
    }
    void new_block(const Json &block) {
        close_block();
        active = static_cast<int>(blocks.size());
        blocks.push_back(block);
        if (req.stream)
            event({{"type", "content_block_start"}, {"index", active}, {"content_block", block}});
    }
    void delta(const Json &data) {
        event({{"type", "content_block_delta"}, {"index", active}, {"delta", data}});
    }

  public:
    Response(int s, const Request &r, unsigned long serial, const SessionUsage *u)
        : fd(s), req(r), usage(u), id((r.anthropic ? "msg_" : "chatcmpl-") + std::to_string(serial)) {}
    void text(const std::string &value, bool thinking) {
        if (value.empty() || (thinking && req.hide_thinking))
            return;
        start();
        if (req.anthropic) {
            const std::string key = thinking ? "thinking" : "text";
            if (active < 0 || blocks[active]["type"] != key)
                new_block({{"type", key}, {key, ""}});
            if (req.stream)
                delta({{"type", key + "_delta"}, {key, value}});
            else
                blocks[active][key].get_ref<std::string &>() += value;
        } else if (req.stream) {
            event(openai({{thinking ? "reasoning_content" : "content", value}}, nullptr, true));
        } else
            (thinking ? thoughts : answer) += value;
    }
    bool tool(const std::string &json) {
        auto call = Json::parse(json, nullptr, false);
        if (!call.is_object())
            return false;
        if (call.contains("function"))
            call = Json(call.at("function"));
        if (!call.is_object() || !call["name"].is_string() || call["name"] == "")
            return false;
        auto args = call.contains("arguments") ? call.at("arguments") : Json::object();
        if (args.is_string())
            args = Json::parse(args.get<std::string>(), nullptr, false);
        if (!args.is_object())
            return false;
        start();
        auto call_id = "call_" + id + "_" + std::to_string(calls.size());
        Json fn{{"id", call_id},
                {"type", "function"},
                {"function", {{"name", call["name"]}, {"arguments", encode(args)}}}};
        if (req.anthropic) {
            new_block({{"type", "tool_use"},
                       {"id", call_id},
                       {"name", call["name"]},
                       {"input", req.stream ? Json::object() : args}});
            if (req.stream)
                delta({{"type", "input_json_delta"}, {"partial_json", encode(args)}});
            close_block();
        } else if (req.stream) {
            fn["index"] = calls.size();
            event(openai({{"tool_calls", Json::array({fn})}}, nullptr, true));
        }
        calls.push_back(std::move(fn));
        return true;
    }
    void fail(const std::string &why) {
        Json err{{"type", "error"}, {"error", {{"type", "api_error"}, {"message", why}}}};
        if (!started)
            reply(fd, "500 Internal Server Error", err);
        else
            event(err);
    }
    void finish(unsigned used, bool truncated) {
        start();
        if (req.anthropic) {
            close_block();
            const auto reason = truncated ? "max_tokens" : calls.empty() ? "end_turn" : "tool_use";
            if (!req.stream)
                reply(fd, "200 OK", anthropic(reason, used));
            else {
                event({{"type", "message_delta"},
                       {"delta", {{"stop_reason", reason}, {"stop_sequence", nullptr}}},
                       {"usage", {{"output_tokens", used}}}});
                event({{"type", "message_stop"}});
            }
        } else {
            const auto reason = truncated ? "length" : calls.empty() ? "stop" : "tool_calls";
            if (req.stream) {
                event(openai(Json::object(), reason, true));
                write_all(fd, "data: [DONE]\n\n");
            } else {
                Json msg{{"role", "assistant"}, {"content", answer}};
                if (!thoughts.empty())
                    msg["reasoning_content"] = thoughts;
                if (!calls.empty())
                    msg["tool_calls"] = calls;
                auto result = openai(msg, reason, false);
                result["usage"] = {{"prompt_tokens", input_tokens()},
                                   {"completion_tokens", used},
                                   {"total_tokens", input_tokens() + used}};
                reply(fd, "200 OK", result);
            }
        }
    }
};

// Hold only an incomplete UTF-8 character, a possible marker, or the current
// tool payload. Markers and arguments may span any number of model callbacks.
class Decoder {
    Response &sink;
    const Request &req;
    static constexpr View think = "<think>", end_think = "</think>";
    static constexpr View tool = "<tool_call>", end_tool = "</tool_call>";
    std::string prefix, payload, output;
    bool special{};
    bool thinking{}, in_tool{}, limited{};
    unsigned remaining{}, used{}, thought_tokens{};

    void flush() {
        sink.text(output, thinking);
        output.clear();
    }
    void literal(char ch) {
        if (thinking && ++thought_tokens > req.thinking_limit) {
            limited = true;
            return;
        }
        const unsigned char code = ch;
        if (code < 128)
            remaining = 0;
        else if (code >= 240)
            remaining = 3;
        else if (code >= 224)
            remaining = 2;
        else if (code >= 192)
            remaining = 1;
        else if (remaining)
            --remaining;
        output += ch;
    }
    void consume(char ch) {
        if (in_tool) {
            payload += ch;
            if (payload.ends_with(end_tool)) {
                payload.resize(payload.size() - end_tool.size());
                if (!sink.tool(payload))
                    sink.text(std::string(tool) + payload + std::string(end_tool), false);
                payload.clear();
                in_tool = false;
            }
            return;
        }
        prefix += ch;
        while (!prefix.empty()) {
            if ((!special && (prefix == think || prefix == end_think)) || (!thinking && prefix == tool)) {
                flush();
                if (prefix == tool)
                    in_tool = true;
                else
                    thinking = prefix == think;
                prefix.clear();
                break;
            }
            if ((!special && (think.starts_with(prefix) || end_think.starts_with(prefix))) ||
                (!thinking && tool.starts_with(prefix)))
                break;
            literal(prefix.front());
            prefix.erase(0, 1);
        }
    }

  public:
    Decoder(Response &s, const Request &r,bool raw=false) : sink(s), req(r),special(raw),thinking(raw&&!r.hide_thinking) {}
    bool token(int32_t id,View bytes){
       if(!special || (id!=248069 && id!=248068))return feed(bytes);
       for(char ch:prefix)literal(ch);
       prefix.clear();flush();
       thinking=id==248068 && !req.hide_thinking;
       return true;
    }
    bool feed(View bytes) {
        for (const char ch : bytes) {
            ++used;
            consume(ch);
            if (limited)
                return false;
        }
        if (!remaining)
            flush();
        return true;
    }
    void finish(const SessionUsage *usage) {
        if (in_tool)
            sink.text(std::string(tool) + payload, false);
        for (auto ch : prefix)
            literal(ch);
        flush();
        if (usage)
            sink.finish(usage->generated_tokens, usage->hit_limit);
        else
            sink.finish(used, limited || used >= req.max_tokens);
    }
};

// A single generation at a time keeps the model's memory footprint bounded.
// Only the control thread serializes SSE or touches the network.
void generate(int fd, const Options &opts, const Request &req, unsigned long serial, VerifyPolicy policy) {
    SessionUsage usage;
    Response response(fd, req, serial, opts.xh2 ? &usage : nullptr);
    auto decoding = req;
    // XH2 budgets are enforced at token boundaries by the generation loop.
    if (opts.xh2)
        decoding.thinking_limit = UINT32_MAX;
    Decoder decoder(response, decoding,opts.xh2);
    std::mutex mutex;
    std::condition_variable cv;
    using Events=std::deque<std::pair<int32_t,std::string>>;
    Events queue;
    bool done = false;
    Result<void> status;
    std::jthread worker([&](std::stop_token stop) {
        Result<void> result;
        try {
            result = pin_compute(0);
            if (result.ok()) {
                auto emit = [&](char byte) {
                    if (stop.stop_requested())
                        return false;
                    std::lock_guard lock(mutex);
                    if(queue.empty())queue.emplace_back(-1,"");
                    queue.back().second+=byte;
                    if (queue.size() == 1)
                        cv.notify_one();
                    return true;
                };
                if (opts.xh2)
                    result =
                        run_qwen_session(opts.model, req.prompt, req.max_tokens, req.temperature, req.top_p,
                                         req.top_k, emit, 8, !req.hide_thinking, &usage, req.thinking_limit,policy,
                     [&](int32_t token,View bytes){
                        if(stop.stop_requested())return false;
                        std::lock_guard lock(mutex);
                        queue.emplace_back(token,bytes);
                        cv.notify_one();return true;
                     });
                else
                    result = run_byte_model(opts.model, req.prompt, req.max_tokens, req.temperature,
                                            req.top_p, req.top_k, emit,8,policy);
            }
        } catch (const std::exception &e) {
            result = Error{ErrCode::IoError, 0, e.what()};
        }
        std::lock_guard lock(mutex);
        status = std::move(result);
        done = true;
        cv.notify_one();
    });
    Events batch;
    while (true) {
        {
            std::unique_lock lock(mutex);
            cv.wait(lock, [&] { return done || !queue.empty(); });
            if (done && queue.empty())
                break;
            batch.swap(queue);
        }
        if (!std::all_of(batch.begin(),batch.end(),[&](auto &e){return decoder.token(e.first,e.second);})) {
            worker.request_stop();
            break;
        }
        batch.clear();
    }
    worker.join();
    if (status.ok())
        decoder.finish(opts.xh2 ? &usage : nullptr);
    else
        response.fail(status.error().message);
}

using Clock = std::chrono::steady_clock;
struct Socket {
    int fd;
    explicit Socket(int value) : fd(value) {}
    Socket(Socket &&other) noexcept : fd(std::exchange(other.fd, -1)) {}
    Socket &operator=(Socket &&other) noexcept {
        std::swap(fd, other.fd);
        return *this;
    }
    ~Socket() {
        if (fd >= 0)
            close(fd);
    }
};
struct Job {
    Socket socket;
    Request req;
    Clock::time_point arrival;
};
class Admission {
    const Options &opts;
    std::mutex mutex;
    std::condition_variable_any ready;
    std::deque<Job> queue;
    double seconds = 1;
    std::jthread dispatcher;
    void run(std::stop_token stop) {
        auto pin = pin_control(1);
        if (!pin.ok()) {
            std::cerr << pin.error().message << '\n';
            return;
        }
        std::optional<uint64_t> last;
        unsigned promotions = 0;
        unsigned long serial = 0, hits = 0;
        for (;;) {
            std::unique_lock lock(mutex);
            if (!ready.wait(lock, stop, [&] { return !queue.empty(); }))
                return;
            auto next = queue.begin();
            if (last && promotions < 4) {
                auto match =
                    std::find_if(next, queue.end(), [&](const Job &j) { return j.req.prefix == *last; });
                if (match != queue.end())
                    next = match;
            }
            promotions = next == queue.begin() ? 0 : promotions + 1;
            Job job = std::move(*next);
            queue.erase(next);
            lock.unlock();
            auto start = Clock::now();
            job.req.wait_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(start - job.arrival).count();
            job.req.hit = last == job.req.prefix;
            last = job.req.prefix;
            ++serial;
            hits += job.req.hit;
            std::cerr << "dispatch=" << serial << " prefix=" << *last << " hit=" << job.req.hit
                      << " prefix_hits=" << hits << " promotions=" << promotions
                      << " wait_ms=" << job.req.wait_ms << '\n';
            try {
                auto policy=opts.policy;
                policy.waiting=[this]{std::lock_guard guard(mutex);return unsigned(queue.size());};
                generate(job.socket.fd, opts, job.req, serial,policy);
            } catch (const ClientGone &) {
            } catch (const std::exception &e) {
                std::cerr << "Request failed: " << e.what() << '\n';
            }
            lock.lock();
            seconds = .8 * seconds + .2 * std::chrono::duration<double>(Clock::now() - start).count();
        }
    }

  public:
    explicit Admission(const Options &o) : opts(o), dispatcher([this](std::stop_token stop) { run(stop); }) {}
    void submit(Socket client, Request req) {
        std::unique_lock lock(mutex);
        if (queue.size() < opts.max_queue) {
            queue.push_back({std::move(client), std::move(req), Clock::now()});
            ready.notify_one();
            return;
        }
        auto retry = std::max(1LL, static_cast<long long>(std::ceil(seconds)));
        lock.unlock();
        Json error = {{"error", {{"type", "rate_limit_error"}, {"message", "Inference queue is full"}}}};
        if (req.anthropic)
            error["type"] = "error";
        else
            error["error"]["code"] = "rate_limit_exceeded";
        reply(client.fd, "429 Too Many Requests", error, "Retry-After: " + std::to_string(retry) + "\r\n");
    }
};
volatile std::sig_atomic_t stopping = 0;
void shutdown_requested(int) { stopping = 1; }
struct Reader {
    Socket client;
    std::string data;
    size_t needed{};
    Clock::time_point expires = Clock::now() + std::chrono::seconds(30);
};
void accept_loop(int server, const Options &opts) {
    std::signal(SIGTERM, shutdown_requested);
    std::signal(SIGINT, shutdown_requested);
    Admission jobs(opts);
    std::vector<Reader> pending;
    std::vector<pollfd> fds;
    while (!stopping) {
        fds.clear();
        fds.push_back({server, POLLIN, 0});
        for (auto &r : pending)
            fds.push_back({r.client.fd, POLLIN, 0});
        if (poll(fds.data(), fds.size(), 100) < 0) {
            if (errno == EINTR)
                continue;
            throw std::system_error(errno, std::generic_category(), "poll");
        }
        // Drain new connections independently of model progress. Limit each
        // pass to keep slow or incomplete bodies from monopolizing the loop.
        if (fds[0].revents)
            for (unsigned i = 0; i < 128; ++i) {
                Socket client(accept4(server, nullptr, nullptr, SOCK_CLOEXEC));
                if (client.fd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK)
                        break;
                    if (errno == EINTR || errno == ECONNABORTED)
                        continue;
                    throw std::system_error(errno, std::generic_category(), "accept");
                }
                if (pending.size() >= 256)
                    continue;
                timeval timeout{30, 0};
                setsockopt(client.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
                pending.push_back({std::move(client), {}});
            }
        for (size_t i = 0; i + 1 < fds.size(); ++i) {
            auto &r = pending[i];
            const int fd = r.client.fd;
            if (Clock::now() < r.expires) {
                if (!fds[i + 1].revents)
                    continue;
                char buf[16384];
                ssize_t n = recv(fd, buf, sizeof buf, MSG_DONTWAIT);
                if (n < 0 && (errno == EAGAIN || errno == EINTR))
                    continue;
                if (n > 0)
                    try {
                        r.data.append(buf, n);
                        if (r.data.size() < r.needed)
                            continue;
                        auto request = parse_request(fd, opts, r.data, r.needed);
                        if (request)
                            jobs.submit(std::move(r.client), std::move(*request));
                    } catch (const Incomplete &) {
                        continue;
                    } catch (const ClientGone &) {
                    } catch (const std::exception &e) {
                        if (r.client.fd >= 0)
                            try {
                                reply(
                                    fd, "400 Bad Request",
                                    {{"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}});
                            } catch (const ClientGone &) {
                            }
                    }
            }
            r.client = Socket(-1);
        }
        std::erase_if(pending, [](auto &r) { return r.client.fd < 0; });
    }
}

int run(int argc, char **argv) {
    Options opts;
    if (auto q = std::getenv("TIINY_MAX_QUEUE"))
        opts.max_queue = number(q);
    for (int i = 1; i < argc; ++i) {
        const View arg(argv[i]);
        if (arg == "--help") {
            std::cout << "tiinyqwen-serve (--model BYTE_RNN.json | --session bundle.json) [--host 127.0.0.1] "
                         "[--port 8080] "
                         "[--verify-mode=greedy|fly] [--fly-tau 0.05] [--max-queue 16] [--default-max-tokens 32768]\n";
            return 0;
        }
        auto eq=arg.find('=');
        if(eq!=arg.npos && opts.policy.option(arg.substr(0,eq),arg.substr(eq+1)))continue;
        if (++i == argc)
            throw std::invalid_argument("Missing option value");
        if(opts.policy.option(arg,argv[i]))continue;
        if (arg == "--session" || arg == "--model") {
            if (!opts.model.empty())
                throw std::invalid_argument("Choose one model or session");
            opts.model = argv[i];
            opts.xh2 = arg == "--session";
        } else if (arg == "--port")
            opts.port = number(argv[i]);
        else if (arg == "--max-queue")
            opts.max_queue = number(argv[i]);
        else if (arg == "--host")
            opts.host = argv[i];
        else if (arg == "--default-max-tokens")
            opts.limit = number(argv[i]);
        else
            throw std::invalid_argument("Unknown option");
    }
    if (!std::ifstream(opts.model))
        throw std::invalid_argument("Expected readable --model or --session");
    if (!opts.max_queue || opts.max_queue > 4096)
        throw std::invalid_argument("Expected queue size 1..4096");
    if (!opts.port || opts.port > 65535 || !opts.limit || opts.limit > 262144)
        throw std::invalid_argument("Invalid port or token limit");
    if (auto limit = enforce_host_limit(); !limit.ok())
        throw std::runtime_error(limit.error().message);
    if (auto pin = pin_control(0); !pin.ok())
        throw std::runtime_error(pin.error().message);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1)
        throw std::invalid_argument("Expected --host IPv4 address");
    int server = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (server < 0)
        throw std::system_error(errno, std::generic_category(), "socket");
    const int reuse = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
    if (bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof addr) < 0 || listen(server, SOMAXCONN) < 0) {
        const auto error = errno;
        close(server);
        throw std::system_error(error, std::generic_category(), "listen");
    }
    std::cerr << (opts.xh2 ? "TiinyQwen XH2" : "TiinyQwen byte model") << " listening at http://" << opts.host
              << ':' << opts.port << '\n';
    Socket listener(server);
    accept_loop(listener.fd, opts);
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
