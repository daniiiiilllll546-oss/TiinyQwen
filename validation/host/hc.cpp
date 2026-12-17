#include "../../src/kernels/hyper_connection.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <fstream>
#include <cassert>
#include <algorithm>
using namespace tiinyqwen;
int main(int argc,char **argv){
 std::mt19937 rng(44);
 auto values=[&](size_t n,float scale){
  std::vector<float> v(n);
  for(auto &a:v)a=std::uniform_real_distribution<float>(-scale,scale)(rng);
  return v;
 };
 std::ofstream out;
 if(argc>1){out.open(argv[1]);out<<"name,iteration,ns,bytes\n";}
 for(int h:{2048,2560}){
 auto w=values(4*h,.2),d=values(4*h*256,.01),u=values(1024,.1);
 for(int b:{1,4,8}){
 auto r=values(b*h*4,1),p=r,x=values(b*h,1),y=values(b*h,0),z=y;
 hyper_connection(r,x,w,d,u,y);hyper_reference(p,x,w,d,u,z);
 float err=0;
 for(auto pair:{std::pair{&r,&p},std::pair{&y,&z}})for(size_t i=0;i<pair.first->size();i++){
 float e=std::abs((*pair.first)[i]-(*pair.second)[i]);assert(e<1e-5f);err=std::max(err,e);}
 std::cout<<"HC H="<<h<<" B="<<b<<" max_abs_error="<<err<<"\n";
 if(argc==1||h!=2048||b!=1)continue;
 for(int i=-2;i<101;i++)for(int t=0;t<2;t++){
 bool fused=t^(i&1);
 auto fn=fused?hyper_connection:hyper_reference;
 p=r;
 auto start=std::chrono::steady_clock::now();
 for(int site=0;site<78;site++)fn(p,x,w,d,u,z);
 auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
 assert(std::isfinite(z.back()));
 // Logical intermediate writes + reads, excluding parameters and common streams.
 if(i>=0)out<<(fused?"HC_fused":"HC_unfused")<<","<<i<<","<<ns<<","<<(fused?0:78*4*h*5*4)<<"\n";
 }
 }
 }
}
