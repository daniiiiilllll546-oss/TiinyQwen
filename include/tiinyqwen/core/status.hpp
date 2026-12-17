#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace tiinyqwen {
enum class ErrCode : uint32_t {
    Ok = 0,
    InvalidArg,
    IoError,
    AlignmentError,
    HalError,
    ModelMismatch,
    OutOfMemory,
    Timeout,
    DeviceReset
};
struct Error {
    ErrCode code{ErrCode::Ok};
    int32_t vendor_status{0};
    std::string message{};
};
template <typename T> class [[nodiscard]] Result {
  public:
    Result(T val) : data_(std::move(val)) {}
    Result(Error err) : data_(std::move(err)) {}
    [[nodiscard]] bool ok() const noexcept { return std::holds_alternative<T>(data_); }
    [[nodiscard]] const T &value() const { return std::get<T>(data_); }
    [[nodiscard]] T &value() { return std::get<T>(data_); }
    [[nodiscard]] const Error &error() const { return std::get<Error>(data_); }

  private:
    std::variant<T, Error> data_;
};
template <> class [[nodiscard]] Result<void> {
  public:
    Result() = default;
    Result(Error err) : err_(std::move(err)), ok_(false) {}
    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] const Error &error() const { return err_; }

  private:
    Error err_{};
    bool ok_{true};
};
enum class DType : uint8_t { FP32, FP16, BF16, FP8_E4M3, INT8, INT32, UINT8, Q2_0, Q4_0, IQ4_NL, K8V4, Q8_0 };
struct TensorDesc {
    std::string name{};
    std::array<int64_t, 6> shape{1, 1, 1, 1, 1, 1};
    uint8_t ndim{1};
    DType dtype{DType::FP16};
    size_t byte_size{0};
};
struct BufferHandle {
    uint64_t id{0};
    size_t size{0};
    size_t offset{0};
    bool is_device{false};
};
struct ModuleHandle {
    uint64_t id{0};
};
struct StreamHandle {
    uint64_t id{0};
};
struct WeightMgrHandle {
    uint64_t id{0};
};
} // namespace tiinyqwen
