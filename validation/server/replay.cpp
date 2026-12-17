// Feed known raw tokenizer events through the production HTTP scheduler and SSE encoder.
#include "tiinyqwen/spec/speculative_loop.hpp"
namespace tiinyqwen {
Result<void> replay(std::string_view,std::string_view prompt,uint32_t,float,float,uint32_t,const std::function<bool(char)>&,uint32_t,bool thinking,SessionUsage *usage,uint32_t,VerifyPolicy,TokenSink consumer){
 auto send=[&](int id,std::string_view piece){++usage->generated_tokens;return consumer(id,piece);};
 if(thinking){
   if(prompt=="normal")send(100,"work");
   if(prompt=="code"){
      send(101,"```<think></thi");send(102,"nk>```");
   }
   send(248069,"</think>");
 }
 send(103,"answer");
 return {};
}
}
#define run_qwen_session replay
#include "../../apps/tiinyqwen-serve.cpp"
