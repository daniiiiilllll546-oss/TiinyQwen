#include "tiinyqwen/ple/ple_table_store.hpp"
#include <cassert>
#include <cstdio>
#include <random>
using namespace tiinyqwen;
int main() {
    constexpr std::array<uint64_t,3> mul={23703573157769ULL,20109073645365ULL,8052911324071ULL};
    constexpr std::array<uint64_t,16> primes={
        10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
        10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
    assert(PleTableStore::derive_splitmix64_multipliers(1234,0,248320)==mul);
    assert(PleTableStore::compute_head_primes(10000000)==primes);
    auto table=PleTableStore::create_index({});
    assert(table.ok() && table.value().padded_total_rows()==160003584);
    unsigned count=0;
    auto compare=[&](uint64_t c0,uint64_t c1,uint64_t c2) {
        std::array<uint64_t,16> actual;
        table.value().compute_token_rows(c0,c1,c2,actual);
        if(c1==248044) c2=248044;
        auto token=[](uint64_t c)->uint64_t {return c==248056 || c==248057 ? 248056 : c;};
        const uint64_t bi=token(c0)*mul[0] ^ token(c1)*mul[1];
        const uint64_t tri=bi ^ (token(c2)*mul[2]);
        uint64_t base=0;
        for(unsigned h=0;h<16;++h) {
            assert(actual[h]==base+(h<8 ? bi : tri)%primes[h]);
            base+=primes[h];
        }
        ++count;
    };
    constexpr int special[]={0,42,248044,248056,248057,248319};
    for(int a:special) for(int b:special) for(int c:special) compare(a,b,c);
    std::mt19937 rng(1234);
    for(int i=0;i<10000;++i) {
        uint32_t a=rng()%248320,b=rng()%248320,c=rng()%248320;
        compare(a,b,c);
    }
    std::printf("Qwen4 PLE XOR reference: special triples=216 random triples=10000 rows=%u mismatches=0\n",count*16);
}
