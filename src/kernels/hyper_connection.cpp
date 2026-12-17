#include "hyper_connection.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace tiinyqwen {
namespace {
template<bool fused> void run(std::span<float> r,HCView x,HCView w,HCView d,HCView u,std::span<float> y){
 const size_t width=w.size(),h=width/4;
 if((h!=2048&&h!=2560)||width!=4*h||x.empty()||x.size()%h||r.size()!=x.size()*4||y.size()!=x.size()||d.size()!=width*256||u.size()!=256*4)throw std::invalid_argument("HC geometry");
 alignas(64) float norm[10240],weighted[10240];
 for(size_t b=0;b<x.size();b+=h){
  float *p=r.data()+b*4;
  alignas(64) float z[256]{};
  float inv[4],g[4]{};
  for(unsigned s=0;s<4;s++){
   float sum=0;
   for(size_t j=s*h;j<(s+1)*h;j++)sum+=p[j]*p[j];
   inv[s]=1/std::sqrt(sum/h+1e-6f/256);
   if constexpr(!fused)for(size_t j=s*h;j<(s+1)*h;j++)norm[j]=p[j]*inv[s]*(1+w[j]);
  }
  for(unsigned s=0;s<4;s++)for(size_t j=s*h;j<(s+1)*h;j++){
   float a=fused?p[j]*inv[s]*(1+w[j]):norm[j];
   #pragma omp simd
   for(unsigned k=0;k<256;k++)z[k]+=a*d[j*256+k];
  }
  for(unsigned k=0;k<256;k++){
   float a=z[k]/(1+std::exp(-z[k]));
   for(unsigned s=0;s<4;s++)g[s]+=a*u[4*k+s];
  }
  float m=*std::max_element(g,g+4),sum=0;
  for(float &v:g)sum+=(v=std::exp(v-m));
  for(float &v:g)v/=sum;
  if constexpr(fused){
   #pragma omp simd
   for(size_t j=0;j<h;j++){
    float a=0;
    for(unsigned s=0;s<4;s++){
     auto i=s*h+j;
     a+=g[s]*(p[i]*inv[s]*(1+w[i]));
     p[i]+=g[s]*x[b+j];
    }
    y[b+j]=a;
   }
  }else{
   for(size_t j=0;j<width;j++)weighted[j]=g[j/h]*norm[j];
   for(size_t j=0;j<h;j++)y[b+j]=weighted[j]+weighted[h+j]+weighted[2*h+j]+weighted[3*h+j];
   for(size_t j=0;j<width;j++)p[j]+=g[j/h]*x[b+j%h];
  }
 }
}
}
void hyper_connection(std::span<float> r,HCView x,HCView w,HCView d,HCView u,std::span<float> y){run<true>(r,x,w,d,u,y);}
void hyper_reference(std::span<float> r,HCView x,HCView w,HCView d,HCView u,std::span<float> y){run<false>(r,x,w,d,u,y);}
}
