#include <mutex>
#include <atomic>
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/types.hpp"
#include "tiinyqwen/ple/ple_table_store.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <linux/io_uring.h>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
using namespace tiinyqwen;
namespace {
unsigned row_bytes=72;
constexpr unsigned block = 4096, shards = 128, warmup = 5;
constexpr uint64_t rows_per_shard = 1250028;
constexpr size_t hash_repeat = 1024;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class T> T take(Result<T> r) {
    if (!r.ok())
        throw std::runtime_error(r.error().message);
    if constexpr (!std::is_void_v<T>)
        return std::move(r.value());
}
struct Fixture {
    std::filesystem::path dir;
    Fixture() {
        std::string path=(std::filesystem::temp_directory_path()/"tq-audit-ple-XXXXXX").string();
        require(mkdtemp(path.data()) != nullptr, "mkdtemp");
        dir = path;
    }
    ~Fixture() {
        std::error_code e;
        std::filesystem::remove_all(dir, e);
    }
};
struct Batch {
    std::array<int32_t, 8> tokens;
    std::array<int32_t, 2> prev;
    std::array<uint64_t, 128> rows;
    uint64_t expected;
};
struct Read {
    int fd;
    off_t offset;
    size_t bytes;
};
struct ReadLog {
    size_t calls{}, bytes{};
    std::array<Read, 128> reads{};
} log_io;
std::mutex logging;
std::atomic<int> active{}, concurrency{};
uint64_t proc_read() {
    std::ifstream input("/proc/self/io");
    std::string label;
    uint64_t value;
    while (input >> label >> value)
        if (label == "read_bytes:")
            return value;
    throw std::runtime_error("missing /proc/self/io read_bytes");
}
float scale(uint64_t row) { return float(row % 31 + 1) / 32.f; }
using Page = std::array<unsigned char, block>;
using FilePages = std::map<uint64_t, Page>;
void build(Fixture &fixture, const PleTableStore &index, std::vector<Batch> &batches) {
    std::mt19937 rng(1234);
    std::array<FilePages, shards> pages;
    std::set<std::pair<unsigned, uint64_t>> assigned;
    for (auto &sample : batches) {
        std::set<std::pair<unsigned, uint64_t>> needed;
        // No requested 4 KiB sector may recur in any measured or warmup call.
        for (;;) {
            sample.expected = 0;
            needed.clear();
            bool distinct = true;
            for (auto &x : sample.tokens)
                x = rng() % 248320;
            for (auto &x : sample.prev)
                x = rng() % 248320;
            auto prev = sample.prev;
            for (unsigned p = 0; p < 8; ++p) {
                index.compute_token_rows(sample.tokens[p], prev[1], prev[0],
                                         std::span<uint64_t, 16>(sample.rows.data() + 16 * p, 16));
                prev = {prev[1], sample.tokens[p]};
            }
            for (uint64_t row : sample.rows) {
                unsigned file = row / rows_per_shard;
                uint64_t offset = (row % rows_per_shard) * row_bytes;
                for (uint64_t page = offset / block; page <= (offset + row_bytes - 1) / block; ++page) {
                    auto key = std::pair{file, page};
                    if (assigned.contains(key) || !needed.insert(key).second)
                        distinct = false;
                    sample.expected += block;
                }
            }
            if (distinct)
                break;
        }
        assigned.insert(needed.begin(), needed.end());
        for (uint64_t row : sample.rows) {
            unsigned file = row / rows_per_shard;
            uint64_t offset = (row % rows_per_shard) * row_bytes;
            std::array<unsigned char, 136> packed;
            packed.fill(0xf1);
            uint16_t d = to_fp16(scale(row));
            for (unsigned i = 0; i < row_bytes; i += (row_bytes==136?34:18))
                std::memcpy(packed.data() + i, &d, 2);
            for (unsigned i = 0; i < row_bytes; ++i)
                pages[file][(offset + i) / block][(offset + i) % block] = packed[i];
        }
    }
    for (unsigned s = 0; s < shards; ++s) {
        auto path = fixture.dir / (std::to_string(s + 1000) + ".bin");
        int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        require(fd >= 0, "open fixture");
        require(!ftruncate(fd, ((rows_per_shard * row_bytes + block - 1) / block) * block), "ftruncate");
        for (const auto &[page, bytes] : pages[s])
            require(pwrite(fd, bytes.data(), block, page * block) == block, "pwrite");
        require(!fsync(fd), "fsync");
        for (const auto &[page, bytes] : pages[s])
            require(lseek(fd, page * block, SEEK_DATA) == off_t(page * block) &&
                        lseek(fd, page * block, SEEK_HOLE) >= off_t((page + 1) * block),
                    "hole at measured sector");
        require(!posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), "fadvise");
        require(!close(fd), "close fixture");
    }
    std::cout << "fixture=" << fixture.dir << " sparse shards=" << shards << " rows_per_shard=" << rows_per_shard
              << " distinct_written_and_SEEK_DATA_verified_sectors=" << assigned.size()
              << " sector_bytes=4096\n";
}
using Clock = std::chrono::steady_clock;
uint64_t ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}
void summary(std::string label, std::vector<double> data) {
    std::sort(data.begin(), data.end());
    auto quantile = [&](size_t p) { return data.at((p * data.size() + 99) / 100 - 1); };
    std::cout << label << " median=" << quantile(50) << " p99=" << quantile(99) << '\n';
}
} // namespace
extern "C" ssize_t __real_pread(int, void *, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void *dst, size_t count, off_t offset) {
    if (((uintptr_t(dst) | count | uint64_t(offset)) & (block - 1)))
        std::abort();
    int current = ++active;
    int peak = concurrency.load();
    while (current > peak && !concurrency.compare_exchange_weak(peak, current)) {
    }
    auto got = __real_pread(fd, dst, count, offset);
    --active;
    std::lock_guard guard(logging);
    if (log_io.calls >= 128 || got != ssize_t(count))
        std::abort();
    log_io.reads[log_io.calls++] = {fd, offset, size_t(got)};
    log_io.bytes += size_t(got);
    return got;
}
int main(int argc, char **argv) try {
    if (argc != 4)
        throw std::runtime_error("Usage: bench count output.csv mmap|q4|iq4");
    const unsigned samples = std::stoul(argv[1]);
    require(samples != 0 && samples <= 501, "bad sample count");
    take(pin_compute(0));
    io_uring_params params{};
    const int ring = syscall(SYS_io_uring_setup, 2, &params);
    if (ring < 0) {
        int e = errno;
        std::cout << "io_uring_setup(2)=-1 errno=" << e << " (" << std::strerror(e) << ")\n";
    } else {
        close(ring);
        std::cout << "io_uring_setup(2) succeeded\n";
    }
    Fixture fixture;
    PleConfig cfg;
    cfg.lru_cache_rows = 0;
    cfg.use_direct_io = true;
    std::string mode(argv[3]);
    const bool ram = mode.ends_with("mmap"), q4 = !mode.starts_with("iq4"), q8=mode.starts_with("q8");
    if(q8)row_bytes=136;
    bool uring=mode=="uring";
    if(uring && ring<0) throw std::runtime_error("io_uring unavailable");
    cfg.use_mmap = ram;
    cfg.storage_dtype = q8?DType::Q8_0:q4 ? DType::Q4_0 : DType::IQ4_NL;
    // Force pread only if the host supports io_uring and this benchmark
    // needs to exercise the portable fallback explicitly.
    cfg.prefer_uring = uring || ring < 0;
    std::cout << "mode=" << mode << " prefer_uring=" << cfg.prefer_uring << "\n";
    auto index = take(PleTableStore::create_index(cfg));
    std::vector<Batch> batches(samples + warmup);
    build(fixture, index, batches);
    auto table = take(PleTableStore::open(fixture.dir.string(), cfg));
    std::array<uint16_t, 128 * 128> out;
    // Populate and touch every measured page before timing mmap. The full
    // table is sparse. Only the working set is made resident on this host.
    if (ram)
        for (auto &batch : batches)
            take(table.gather_batch_fp16(batch.tokens, batch.prev, out));
    std::ofstream csv(argv[2]);
    csv << "sample,splitmix1024_ns,derive_plus_gather_ns,pread_count,pread_returned_bytes,proc_read_bytes\n";
    std::vector<double> hash_us, latency_us, mb_s;
    uint64_t bytes = 0, calls = 0, kernel = 0, sink = 0;
    std::set<int> direct_files;
    for (unsigned i = 0; i < batches.size(); ++i) {
        auto &sample = batches[i];
        auto start = Clock::now();
        for (unsigned j = 0; j < hash_repeat; ++j) {
            auto mul = PleTableStore::derive_splitmix64_multipliers(1234, 0, 248320);
            sink += mul[j % 3];
        }
        auto hash_ns = ns(start);
        log_io = {};
        auto before = proc_read();
        start = Clock::now();
        auto mul = PleTableStore::derive_splitmix64_multipliers(1234, 0, 248320);
        auto gathered = table.gather_batch_fp16(sample.tokens, sample.prev, out);
        auto duration = ns(start);
        auto kernel_delta = proc_read() - before;
        take(std::move(gathered));
        constexpr std::array<uint64_t, 3> golden{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
        require(mul == golden && log_io.calls == (ram || uring ? 0 : 128) &&
                    log_io.bytes == (ram || uring ? 0 : sample.expected),
                "multipliers or direct read mismatch");
        std::multiset<std::pair<off_t, size_t>> seen;
        for (size_t j = 0; j < log_io.calls; ++j) {
            auto entry = log_io.reads[j];
            if (direct_files.insert(entry.fd).second) {
                int flags = fcntl(entry.fd, F_GETFL);
                require(flags >= 0 && (flags & O_DIRECT), "file not opened O_DIRECT");
            }
            seen.emplace(entry.offset, entry.bytes);
        }
        for (unsigned r = 0; r < 128; ++r) {
            if (!ram && !uring) {
                auto offset = sample.rows[r] % rows_per_shard * row_bytes;
                auto it = seen.find(
                    {off_t(offset / block * block), block * (1 + int(offset % block + row_bytes > block))});
                require(it != seen.end(), "offset/size");
                seen.erase(it);
            }
            float d = scale(sample.rows[r]);
            auto lo = to_fp16((q8?-15:q4 ? -7 : -104) * d), hi = to_fp16((q8?-15:q4 ? 7 : 113) * d);
            for (unsigned j = 0; j < 128; ++j)
                require(out[r * 128 + j] == (j % 32 < 16 ? lo : hi), "decoded values");
        }
        if (i < warmup)
            continue;
        if(uring){require(!log_io.calls && kernel_delta==sample.expected,"uring coverage");log_io.bytes=sample.expected;}
        calls += log_io.calls;
        bytes += log_io.bytes;
        kernel += kernel_delta;
        hash_us.push_back(hash_ns / (1000. * hash_repeat));
        latency_us.push_back(duration / 1000.);
        mb_s.push_back((ram ? 128 * row_bytes : log_io.bytes) * 1000. / duration);
        csv << i - warmup << ',' << hash_ns << ',' << duration << ',' << log_io.calls << ',' << log_io.bytes
            << ',' << kernel_delta << '\n';
    }
    csv.close();
    require(csv.good(), "output CSV");
    require(kernel == bytes, "read_bytes delta mismatch");
    require(ram || uring || (direct_files.size() == 128 && concurrency > 1), "pread coverage");
    std::cout << "peak_concurrent_pread=" << concurrency << "\n";
    std::cout << "measured_batches=" << samples << " warmup=" << warmup
              << " B=8 heads=16 rows_per_batch=128 dim=128 row_bytes="<<row_bytes<<" LRU=0\n"
              << "pread calls=" << calls << " bytes=" << bytes << " /proc/self/io.read_bytes_delta=" << kernel
              << " F_GETFL_O_DIRECT_fds=" << direct_files.size() << " decode_checks=PASS\n"
              << "nearest_rank p50,p99; splitmix averaged per 1024-call batch; checksum=" << sink << '\n';
    std::cout << std::fixed << std::setprecision(9);
    summary("splitmix64_us_per_derivation", hash_us);
    std::cout << std::setprecision(3);
    summary("splitmix64_plus_128_row_" + mode + "_gather_us", latency_us);
    std::cout << std::setprecision(9);
    summary(ram ? "mmap_packed_MB/s" : "O_DIRECT_pread_returned_MB/s", mb_s);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
