#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef signed char L;
static uint64_t s0=88172645463325252ULL;
static inline uint64_t rn(void){s0^=s0<<13;s0^=s0>>7;s0^=s0<<17;return s0;}
static inline double ru(void){return (rn()>>11)*(1.0/9007199254740992.0);}
void seed(uint64_t s){s0=s*0x9E3779B97F4A7C15ULL^88172645463325252ULL;if(!s0)s0=1;for(int i=0;i<20;i++)rn();}
#define MX 4096
/* one move at a random place; pins = probability of proposing an insertion that is then accepted w.p. acc */
static inline int step(L*w,int m,int n,double pins){
  int a,b;
  if(pins>0 && ru()<pins && m<MX-2){int p=rn()%(m+1);int g=1+rn()%(n-1);if(rn()&1)g=-g;memmove(w+p+2,w+p,m-p);w[p]=g;w[p+1]=-g;return m+2;}
  if(m<2)return m;
  int p=rn()%(m-1);a=w[p];b=w[p+1];
  if(a==-b){memmove(w+p,w+p+2,m-p-2);return m-2;}
  int d=abs(abs(a)-abs(b));
  if(d>=2){w[p]=b;w[p+1]=a;return m;}
  if(d==1&&p+2<m){int c=w[p+2];if(abs(c)==abs(a)){int e=a>0?1:-1,f=c>0?1:-1,g=b>0?1:-1;int i=abs(a),j=abs(b);
     if(!(e==f&&g!=e)){w[p]=f*j;w[p+1]=g*i;w[p+2]=e*j;}}}
  return m;}
/* free walk with insertions until length >= target, then nmix length-neutral moves */
int scramble(L*w,int m,int n,int target,double pins,long nmix){while(m<target)m=step(w,m,n,pins);for(long i=0;i<nmix;i++)m=step(w,m,n,0);return m;}
/* annealing: insertion probability decays geometrically from p0 to p1; keeps the best; stop when best<=goal. returns best, moves used in *used */
int anneal(L*w,int m,int n,long nm,double p0,double p1,int goal,L*best,long*used){
  int b=m;memcpy(best,w,m);double p=p0;double f=(p0>0)?pow(p1/p0,1024.0/nm):1;long t;
  for(t=0;t<nm&&b>goal;t++){if((t&1023)==0&&t)p*=f;m=step(w,m,n,p);if(m<b){b=m;memcpy(best,w,m);}}
  *used=t;return b;}
/* fixed scramble: keeps the length near target during the whole mixing (insert when below target) */
int scramble2(L*w,int m,int n,int target,double pins,long nmix){for(long i=0;i<nmix;i++)m=step(w,m,n,m<target?pins:0);return m;}
