#include "tiinyqwen/spec/speculative_loop.hpp"
#include "tiinyqwen/core/types.hpp"
#include "../src/server/reasoning.hpp"
#include <cassert>
#include <cstdio>
using namespace tiinyqwen;
unsigned verify(DeviceBackend &d,bool fly){
 GdnRingConfig c;c.num_gdn_layers=c.num_value_heads=1;c.head_dim=2;c.conv_channels=c.ple_width=4;
 auto r=GdnRollbackRing::create(d,c);assert(r.ok());
 auto &ring=r.value();
 LoopBindings b;b.policy.fly=fly;b.backend=&d;b.ring=&ring;b.vocab=3;
 b.propose=[](auto,auto,auto draft)->Result<void>{std::fill(draft.begin(),draft.end(),1);return {};};
 unsigned calls=0;
 b.evaluate=[&](auto,auto tokens,auto logits,auto,auto,auto)->Result<void>{
 ++calls;
 for(unsigned i=0;i<tokens.size();i++){
 logits[i*3]=1;logits[i*3+1]=i<3?.98f:.5f;
 assert(d.memset_device(ring.step_buffer(i+1),i+1,ring.slot_byte_size()).ok());
 }
 return {};
 };
 SpeculativeLoop loop(b);int32_t anchor=2;std::vector<int32_t> history;
 auto step=loop.step_greedy_or_sampled(anchor,history);
 assert(step.ok()&&calls==1&&anchor==0);
 std::vector<std::byte> state(ring.slot_byte_size());
 assert(ring.snapshot_active_slot(d,state).ok());
 for(auto x:state)assert(x==std::byte(history.size()));
 return history.size();
}
int main(){
 auto d=create_mock_cpu_backend();assert(d->init().ok());
 assert(verify(*d,false)==1 && verify(*d,true)==4);
 for(unsigned pressure:{0u,3u}){
 AdaptiveWidth a;
 for(unsigned i=0;i<12 && a.width>1;i++)a.observe(a.width,pressure?a.width:1,pressure);
 assert(a.width==1);
 for(unsigned i=0;i<16;i++)a.observe(a.width,a.width,0);
 assert(a.width==8);
 }
 assert(normalize_effort(false)=="none" && normalize_effort("off")=="none" && normalize_effort("disabled")=="none" && normalize_effort("medium")=="low" && normalize_effort("default")=="low" && normalize_effort("max")=="xhigh");
 constexpr unsigned n=8200;
 std::vector<uint8_t> keys(n*512);
 std::vector<uint16_t> q(4096,to_fp16(1));
 for(unsigned i=0;i<n;i++)for(unsigned j=0;j<i%1024;j++)keys[i*512+j%512]+=1;
 for(unsigned tail=0;tail<4;tail++){
 auto pos=IndexShareQsaIndexer::qwen4_positions(keys,q,n*4+tail);
 assert(pos.ok() && pos.value().size()==2048+tail);
 for(unsigned i=0;i<512;i++)for(unsigned j=0;j<4;j++)assert(pos.value()[i*4+j]==4*((i%8)*1024+1023-i/8)+j);
 for(unsigned i=0;i<tail;i++)assert(pos.value()[2048+i]==n*4+i);
 }
 puts("FLy 4 vs greedy 1, rollback, adaptive width, effort aliases, QSA 16Q/2KV x 256 top512 + partial PASS");
}
