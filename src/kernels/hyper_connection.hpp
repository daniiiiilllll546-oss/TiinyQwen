#pragma once
#include <span>
namespace tiinyqwen {
// [B,4,H] residual, [B,H] branch, [4,H] offset, [4H,256] down,
// [256,4] gate. Write the convex mix to [B,H] and inject the branch in place.
using HCView=std::span<const float>;
void hyper_connection(std::span<float> residual,HCView branch,HCView offset,HCView down,HCView gate,std::span<float> mix);
void hyper_reference(std::span<float> residual,HCView branch,HCView offset,HCView down,HCView gate,std::span<float> mix);
}
