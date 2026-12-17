"""Insert additional observations into a temporary copy of the recurrent-state test."""
from pathlib import Path
import sys
src = Path('tests/test_speculative_bit_identity.cpp').read_text()
assert src.count('int main() {') == 1
src = src.split('int main() {')[0]
def after(line, code):
    global src
    assert src.count(line) == 1
    src = src.replace(line, line + '\n' + code)
after('static_assert(sizeof(State) == 112);', '''
std::array<std::array<std::byte, sizeof(State)>, 129> single_step;
unsigned comparisons = 0, rejected_fourth = 0, clipped = 0;''')
after('proposals[i] = (ideal + (i == accepted)) % V;', '''
            if (i == 3) assert(proposals[i] != ideal);''')
after('assert(step.ok() && step.value().accepted_tokens == std::min(B, 1 + accepted));', '''
        const size_t n = result.history.size();
        std::array<std::byte, sizeof(State)> active;
        assert(ring.snapshot_active_slot(*d, active).ok());
        if (!baseline) {
            assert(width == 1 && B == 1);
            single_step.at(n) = active;
        } else {
            assert(width == 8 && accepted == 3 && step.value().accepted_tokens == 4);
            assert(std::equal(result.history.begin(), result.history.end(), baseline->history.begin()));
            assert(active == single_step.at(n));
            ++comparisons;
            if (B == 8) ++rejected_fourth;
            else { assert(B == 4); ++clipped; }
        }''')
after('assert(hit.ok() && hit.value().restored_ckpt_tokens == 64 && ring.active_slot() == 0);', '''
            std::array<std::byte, sizeof(State)> restored;
            assert(ring.snapshot_active_slot(*d, restored).ok());
            assert(restored == single_step.at(64));''')
src += '''
int main() {
    auto base = run(1, 0, nullptr, 0.f);
    auto trace = run(8, 3, &base, 0.f);
    assert(trace == base);
    assert(comparisons == 32 && rejected_fourth == 30 && clipped == 2);
    std::printf("B=8 vs B=1 greedy, k_acc=3 drafts + anchor, state_bytes=%zu, "
                "comparisons=%u, full_width_rejections=%u, clipped_B4=%u, "
                "restored_at_64=equal, tokens=%zu, differing_bytes=0\\n",
                sizeof(State), comparisons, rejected_fourth, clipped, trace.history.size());
}
'''
Path(sys.argv[1]).write_text(src)
