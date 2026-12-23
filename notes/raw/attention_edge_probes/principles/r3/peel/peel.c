// Non-abelian flux unbraiding on a 2D torus. SU(2) as quaternions q0 + i q.sigma. Labels: zero trace (SU2c).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define LM 32
typedef struct{double a[4];} Q;
static inline Q mul(Q x,Q y){Q r;const double*a=x.a,*b=y.a;
 r.a[0]=a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3];
 r.a[1]=a[0]*b[1]+b[0]*a[1]-(a[2]*b[3]-a[3]*b[2]);
 r.a[2]=a[0]*b[2]+b[0]*a[2]-(a[3]*b[1]-a[1]*b[3]);
 r.a[3]=a[0]*b[3]+b[0]*a[3]-(a[1]*b[2]-a[2]*b[1]);return r;}
static inline Q dg(Q x){x.a[1]=-x.a[1];x.a[2]=-x.a[2];x.a[3]=-x.a[3];return x;}
static inline Q nrm(Q x){double n=1/sqrt(x.a[0]*x.a[0]+x.a[1]*x.a[1]+x.a[2]*x.a[2]+x.a[3]*x.a[3]);for(int i=0;i<4;i++)x.a[i]*=n;return x;}
static inline Q sand(Q g,Q x){return mul(mul(g,x),dg(g));} // g x g+
static uint64_t s_[4];
static inline uint64_t rotl(uint64_t x,int k){return(x<<k)|(x>>(64-k));}
static uint64_t nxt(){uint64_t r=rotl(s_[1]*5,7)*9,t=s_[1]<<17;s_[2]^=s_[0];s_[3]^=s_[1];s_[1]^=s_[2];s_[0]^=s_[3];s_[2]^=t;s_[3]=rotl(s_[3],45);return r;}
void seed(uint64_t x){for(int i=0;i<4;i++){x+=0x9e3779b97f4a7c15ULL;uint64_t z=x;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;s_[i]=z^(z>>31);}}
static double un(){return (nxt()>>11)*(1.0/9007199254740992.0);}
static double gs(){double u=un(),v=un();return sqrt(-2*log(u+1e-300))*cos(6.283185307179586*v);}
static Q haar(){Q q;for(int i=0;i<4;i++)q.a[i]=gs();return nrm(q);}
typedef struct{int L;Q U[2][LM*LM];} F;
#define ID(i,j) ((((i)+L)%L)*L+((j)+L)%L)
static inline Q plaq(const F*f,int p){int L=f->L,i=p/L,j=p%L;
 return mul(mul(f->U[0][p],f->U[1][ID(i+1,j)]),mul(dg(f->U[0][ID(i,j+1)]),dg(f->U[1][p])));}
// one hop of the ribbon operator. dir 0:+x 1:-x 2:+y 3:-y. P[] = plaquette cache or NULL. returns next op, link mult if wr
static inline int nb(int L,int p,int d){int i=p/L,j=p%L;return d==0?ID(i+1,j):d==1?ID(i-1,j):d==2?ID(i,j+1):ID(i,j-1);}
static inline Q hop(F*f,const Q*PC,int p,int d,Q A,int wr){int L=f->L,i=p/L,j=p%L;Q t,r;int p2=nb(L,p,d);
 if(d==0){t=sand(dg(f->U[0][p]),A);Q P2=PC?PC[p2]:plaq(f,p2);r=sand(P2,t);if(wr)f->U[1][p2]=nrm(mul(t,f->U[1][p2]));}
 else if(d==3){Q P2=PC?PC[p2]:plaq(f,p2);r=sand(P2,sand(f->U[1][p2],A));if(wr)f->U[0][p]=nrm(mul(A,f->U[0][p]));}
 else{Q P=PC?PC[p]:plaq(f,p);Q Ar=sand(dg(P),A);
  if(d==2){t=sand(dg(f->U[1][p]),Ar);r=t;if(wr)f->U[0][p2]=nrm(mul(dg(t),f->U[0][p2]));}
  else{r=sand(f->U[0][p2],Ar);if(wr)f->U[1][p]=nrm(mul(dg(Ar),f->U[1][p]));}}
 return r;}
typedef struct{int L,N,H;int x[256],y[256];signed char st[256][64];} Truth;
// generator, same process as gelt.flux.flux_pairs (SU2c)
void gen(F*f,Truth*T,int L,int N,int R,int H,double sig){
 f->L=L;T->L=L;T->N=N;T->H=H;Q one={{1,0,0,0}};for(int m=0;m<2;m++)for(int p=0;p<L*L;p++)f->U[m][p]=one;
 char occ[LM*LM];memset(occ,0,sizeof occ);
 for(int k=0;k<N;k++){int x,y;for(;;){x=nxt()%(L*L);int dx=0,dy=0;y=x;for(int h=0;h<H;h++){int d=nxt()%4;T->st[k][h]=d;y=nb(L,y,d);dx+=(d==0)-(d==1);dy+=(d==2)-(d==3);}
   int r=abs(dx)+abs(dy);if(r&&r<=R&&!occ[x]&&!occ[y])break;}
  occ[x]=occ[y]=1;T->x[k]=x;T->y[k]=y;Q A=haar();A.a[0]=0;A=nrm(A);int p=x;
  for(int h=0;h<H;h++){A=nrm(hop(f,0,p,T->st[k][h],A,1));p=nb(L,p,T->st[k][h]);}}
 if(sig>0)for(int m=0;m<2;m++)for(int p=0;p<L*L;p++){double n[3]={sig*gs(),sig*gs(),sig*gs()};double t=sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
   double s=t>0?sin(t)/t:1;Q e={{cos(t),s*n[0],s*n[1],s*n[2]}};f->U[m][p]=mul(f->U[m][p],e);}
 Q g[LM*LM];for(int p=0;p<L*L;p++)g[p]=haar();
 for(int p=0;p<L*L;p++){f->U[0][p]=nrm(mul(mul(g[p],f->U[0][p]),dg(g[nb(L,p,0)])));f->U[1][p]=nrm(mul(mul(g[p],f->U[1][p]),dg(g[nb(L,p,2)])));}}
// project to nearest flat connection with given punctures; at punctures the plaquette is pulled to zero trace.
static double cool(F*f,const char*fl,int ns,double om){int L=f->L;double r=0;
 for(int s=0;s<ns;s++)for(int m=0;m<2;m++)for(int par=0;par<2;par++)for(int p=0;p<L*L;p++){int i=p/L,j=p%L;if(((i+j)&1)!=par)continue;
  // link U_m(p) is in plaquette p and in plaquette q (p - other axis)
  Q U=f->U[m][p],S={{0,0,0,0}};int q=m==0?ID(i,j-1):ID(i-1,j);
  for(int w=0;w<2;w++){int c=w?q:p;Q P=plaq(f,c);Q W; // target plaquette
   Q tg={{1,0,0,0}};if(fl[c]){tg=P;tg.a[0]=0;tg=nrm(tg);}
   // new U = X U with X P = tg (when link enters P from the left) etc.
   Q Un;
   if(m==0&&w==0)Un=mul(mul(tg,dg(P)),U);           // P = U ...
   else if(m==1&&w==0)Un=mul(mul(dg(tg),P),U);      // P = ... U^+
   else if(m==0){ // c=p-yhat: P = A B U^+ D^+ , U^+ = (AB)^+ tg D  -> U = D^+ tg^+ A B
     Q AB=mul(f->U[0][c],f->U[1][nb(L,c,0)]);Un=mul(mul(dg(f->U[1][c]),dg(tg)),AB);}
   else { // c=p-xhat: P = A U C^+ D^+ -> U = A^+ tg D C
     Un=mul(mul(dg(f->U[0][c]),tg),mul(f->U[1][c],f->U[0][nb(L,c,2)]));}
   W=Un;for(int k=0;k<4;k++)S.a[k]+=W.a[k];}
  // om=1: replace by average; om>1 overrelax
  S=nrm(S);for(int k=0;k<4;k++)S.a[k]=U.a[k]+om*(S.a[k]-U.a[k]);f->U[m][p]=nrm(S);}
 for(int p=0;p<L*L;p++){Q P=plaq(f,p);r+=fl[p]?P.a[0]*P.a[0]:1-P.a[0];}
 return r;}
// reference connection: generic holonomy at every active puncture, exact flat elsewhere
static void refcon(F*g,int L,const int*pt,int n,const Q*h){g->L=L;Q one={{1,0,0,0}};for(int m=0;m<2;m++)for(int p=0;p<L*L;p++)g->U[m][p]=one;
 for(int k=1;k<n;k++){int p=pt[k],t=pt[0];Q A=h[pt[k]];while(p/L!=t/L){int d=p/L<t/L?0:1;A=nrm(hop(g,0,p,d,A,1));p=nb(L,p,d);}
  while(p%L!=t%L){int d=p%L<t%L?2:3;A=nrm(hop(g,0,p,d,A,1));p=nb(L,p,d);}}}
// ---- nodes = (plaquette, homotopy class) reached from source by <= Hm hops
#define NM 60000
#define HT 131072
typedef struct{int p,d,par,nbn[4];signed char pd;Q Ar,A;double c0,c1;} Node;
static Node nd[NM];static int nn;static int ht[HT];static int touched[NM];
static uint64_t key(int p,Q r){uint64_t h=p*0x9e3779b97f4a7c15ULL;for(int k=1;k<4;k++){int64_t v=(int64_t)llrint(r.a[k]*1e5+0.217);h^=v+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);h*=0xff51afd7ed558ccdULL;h^=h>>32;}return h;}
static int find(int p,Q r,int*isnew){uint64_t h=key(p,r)&(HT-1);while(ht[h]>=0){Node*n=&nd[ht[h]];if(n->p==p&&fabs(n->Ar.a[1]-r.a[1])+fabs(n->Ar.a[2]-r.a[2])+fabs(n->Ar.a[3]-r.a[3])<1e-5){*isnew=0;return ht[h];}h=(h+1)&(HT-1);}
 if(nn>=NM)return -1;ht[h]=nn;touched[nn]=h;Node*n=&nd[nn];n->p=p;n->Ar=r;n->c0=n->c1=0;n->nbn[0]=n->nbn[1]=n->nbn[2]=n->nbn[3]=-1;*isnew=1;return nn++;}
static int htinit=0;
// explores; W = dual walks of exactly Hw hops, count/4^Hw stored in c0
static void explore(F*v,const Q*PV,F*g,const Q*PG,int src,Q A,Q Ar,int Hm,int Hw){int L=v->L;
 if(!htinit){for(int i=0;i<HT;i++)ht[i]=-1;htinit=1;}for(int i=0;i<nn;i++)ht[touched[i]]=-1;nn=0;
 int nw;int s=find(src,Ar,&nw);nd[s].d=0;nd[s].par=-1;nd[s].A=A;
 for(int k=0;k<nn;k++){if(nd[k].d>=Hm)break;for(int d=0;d<4;d++){if(nd[k].nbn[d]>=0)continue;Q r=hop(g,PG,nd[k].p,d,nd[k].Ar,0);int q=nb(L,nd[k].p,d);int t=find(q,r,&nw);if(t<0)continue;
   if(nw){nd[t].d=nd[k].d+1;nd[t].par=k;nd[t].pd=d;nd[t].A=hop(v,PV,nd[k].p,d,nd[k].A,0);}
   nd[k].nbn[d]=t;nd[t].nbn[d^1]=k;}}
 if(Hw>0){nd[s].c0=1;for(int h=0;h<Hw;h++){int lim=Hw-h; // nodes farther than h have zero weight
   for(int k=0;k<nn;k++){if(nd[k].d>h)break;if(nd[k].c0==0)continue;double w=nd[k].c0*0.25;for(int d=0;d<4;d++){int t=nd[k].nbn[d];if(t>=0)nd[t].c1+=w;}}
   for(int k=0;k<nn;k++){nd[k].c0=nd[k].c1;nd[k].c1=0;}(void)lim;}}}
typedef struct{double s2a,s2b,eps;int Hm,Hw,cool0,cool1,mode;double temp;double thr;} Par;
// log-likelihood ratio of the angle between A and W(y) : gaussian on the sphere vs uniform
static inline double llr(Q A,Q W,double s2){double c=A.a[1]*W.a[1]+A.a[2]*W.a[2]+A.a[3]*W.a[3];double t2=2*(1-c);return log(2/s2)-log(1-exp(-2/s2)>0?1-exp(-2/s2):1)-t2/(2*s2);}
static Q axisof(Q P){P.a[0]=0;return nrm(P);}
typedef struct{int x,y,len;double z,best,pr;signed char path[24];} Cand;
// pair scores for all active fluxes. S = log sum_classes prior*LR ; best class path
static float FT[256*256][12];static int wantft=0;
static void score(F*v,F*g,const int*pt,int n,const Par*P,double*S,Cand*C,double*post_nodes){int L=v->L;Q PV[LM*LM],PG[LM*LM];int id[LM*LM];
 for(int p=0;p<L*L;p++){PV[p]=plaq(v,p);PG[p]=plaq(g,p);id[p]=-1;}
 for(int k=0;k<n;k++)id[pt[k]]=k;for(int k=0;k<n*n;k++)S[k]=-60;
 for(int k=0;k<n;k++){Q A=dg(axisof(PV[pt[k]])),Ar=dg(PG[pt[k]]);explore(v,PV,g,PG,pt[k],A,Ar,P->Hm,P->Hw);if(post_nodes)*post_nodes+=nn;
  double sm[256],bpr[256];double bst[256];if(wantft)for(int a=0;a<n;a++)for(int q=0;q<12;q++)FT[k*n+a][q]=q%4==0?-30:0;int bn[256];for(int a=0;a<n;a++){sm[a]=0;bst[a]=-1e9;bn[a]=-1;}
  for(int t=1;t<nn;t++){int a=id[nd[t].p];if(a<0||a==k)continue;double pr=nd[t].c0+P->eps*pow(0.25,nd[t].d);if(pr<=0)continue;
   double l=log(pr)+llr(nd[t].A,axisof(PV[nd[t].p]),P->s2a+P->s2b*nd[t].d);sm[a]+=exp(l);
   if(wantft){float*w=FT[k*n+a];int q=l>w[0]?0:l>w[4]?1:l>w[8]?2:3;if(q<3){for(int u=2;u>q;u--)memcpy(w+4*u,w+4*(u-1),16);Q A_=nd[t].A,W_=axisof(PV[nd[t].p]);double c_=A_.a[1]*W_.a[1]+A_.a[2]*W_.a[2]+A_.a[3]*W_.a[3];
     w[4*q]=l;w[4*q+1]=acos(c_>1?1:c_<-1?-1:c_)/sqrt(P->s2a/2);w[4*q+2]=nd[t].d;w[4*q+3]=log(pr);}}
   if(l>bst[a]){bst[a]=l;bn[a]=t;bpr[a]=log(pr);}}
  for(int a=0;a<n;a++)if(bn[a]>=0){S[k*n+a]=log(sm[a]+1e-300);Cand*c=&C[k*n+a];c->x=pt[k];c->y=pt[a];c->z=S[k*n+a];c->best=bst[a];c->pr=bpr[a];int t=bn[a];c->len=nd[t].d;while(nd[t].par>=0){c->path[nd[t].d-1]=nd[t].pd;t=nd[t].par;}}}
 }
int nops=0;Cand ops[256];
static void fuse(F*v,const Cand*c){int L=v->L;ops[nops++]=*c;int p=c->x;Q A=dg(axisof(plaq(v,p)));for(int h=0;h<c->len;h++){A=nrm(hop(v,0,p,c->path[h],A,1));p=nb(L,p,c->path[h]);}}
static void sinkhorn(double*M,int n,int it){for(int s=0;s<it;s++){double r[256];for(int i=0;i<n;i++){r[i]=1e-300;for(int j=0;j<n;j++)r[i]+=M[i*n+j];}
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)M[i*n+j]/=sqrt(r[i]*r[j]);}}
static Q refh[LM*LM];static int refinit=0;
static void initref(){if(!refinit){uint64_t k[4];memcpy(k,s_,32);seed(12345);for(int i=0;i<LM*LM;i++)refh[i]=haar();memcpy(s_,k,32);refinit=1;}}
// symmetrised one-pass score matrix (for matching in python). f is noisy links, fl mask
void onepass(F*f,const char*fl,const Par*P,double*S,int*pt,double*nodes){initref();int L=f->L,n=0;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;F v=*f,g;
 if(P->cool0)cool(&v,fl,P->cool0,1.0);refcon(&g,L,pt,n,refh);static Cand C[65536];double T[65536];score(&v,&g,pt,n,P,T,C,nodes);
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){double a=T[i*n+j],b=T[j*n+i],m=a>b?a:b;S[i*n+j]=m+log(0.5*(exp(a-m)+exp(b-m)));}}
// peeling. mate[p]=partner. returns total log score. temp>0: gumbel noise on the choice
double peel(const F*f,const char*fl0,const Par*P,int*mate,double*nodes,double bound){initref();int L=f->L;F v=*f,g;char fl[LM*LM];memcpy(fl,fl0,L*L);
 if(P->cool0)cool(&v,fl,P->cool0,1.0);double tot=0;static Cand C[65536];static double S[65536],M[65536];int pt[256];
 for(;;){int n=0;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;if(!n)break;
  refcon(&g,L,pt,n,refh);score(&v,&g,pt,n,P,S,C,nodes);
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){double a=S[i*n+j],b=S[j*n+i];double m=a>b?a:b;M[i*n+j]=i==j?0:exp(m)*0.5*(exp(a-m)+exp(b-m))+1e-26;}
  // certainty = sinkhorn-normalised weight times share of the best class
  sinkhorn(M,n,30);
  double bs=-1e18;int bi=0,bj=1;double conf=0;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){if(S[i*n+j]<-59)continue;double c=M[i*n+j]*exp(C[i*n+j].best-C[i*n+j].z);double q=log(c+1e-300);if(P->temp>0)q=q/P->temp-log(-log(un()+1e-300)+1e-300);if(q>bs){bs=q;bi=i;bj=j;conf=c;}}
  (void)conf;
  if(bs<-1e17){ // nobody reachable: pair arbitrarily, closest first
   int bd=1e9;for(int i=0;i<n;i++)for(int j=0;j<i;j++){int a=abs(pt[i]/L-pt[j]/L),b=abs(pt[i]%L-pt[j]%L);if(a>L-a)a=L-a;if(b>L-b)b=L-b;if(a+b<bd){bd=a+b;bi=i;bj=j;}}
   mate[pt[bi]]=pt[bj];mate[pt[bj]]=pt[bi];fl[pt[bi]]=fl[pt[bj]]=0;tot-=60;cool(&v,fl,P->cool1+20,1.0);continue;}
  Cand*c=&C[bi*n+bj];tot+=c->best;if(tot<bound&&0)return -1e18;mate[c->x]=c->y;mate[c->y]=c->x;fuse(&v,c);fl[c->x]=fl[c->y]=0;if(P->cool1)cool(&v,fl,P->cool1,1.0);}
 return tot;}
// score of the true history (reverse order, true walks), and residual statistics
double truth(const F*f,const char*fl0,const Par*P,const Truth*T,double*res,int*len){initref();int L=f->L;F v=*f,g;char fl[LM*LM];memcpy(fl,fl0,L*L);if(P->cool0)cool(&v,fl,P->cool0,1.0);double tot=0;nops=0;
 for(int k=T->N-1;k>=0;k--){int pt[256],n=0;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;refcon(&g,L,pt,n,refh);
  Q PV[LM*LM],PG[LM*LM];for(int p=0;p<L*L;p++){PV[p]=plaq(&v,p);PG[p]=plaq(&g,p);}
  int x=T->x[k];Q A=dg(axisof(PV[x])),Ar=dg(PG[x]);explore(&v,PV,&g,PG,x,A,Ar,T->H<P->Hm?T->H:P->Hm,P->Hw);
  Q r=Ar;int p=x;for(int h=0;h<T->H;h++){r=hop(&g,PG,p,T->st[k][h],r,0);p=nb(L,p,T->st[k][h]);}
  int nw=0;int save=nn;int t=find(p,r,&nw);double pr;int d;
  if(nw){pr=0;d=99;nn=save;ht[touched[save]]=-1;}else{pr=nd[t].c0;d=nd[t].d;}
  // displaced physically: follow the shortest representative if known, else true walk
  Cand c;c.x=x;c.y=p;c.pr=log(pr+P->eps*pow(0.25,d<99?d:12));if(d<99){c.len=d;int u=t;while(nd[u].par>=0){c.path[nd[u].d-1]=nd[u].pd;u=nd[u].par;}A=nd[t].A;}
  else{c.len=T->H;for(int h=0;h<T->H;h++)c.path[h]=T->st[k][h];int q=x;for(int h=0;h<T->H;h++){A=hop(&v,PV,q,T->st[k][h],A,0);q=nb(L,q,T->st[k][h]);}}
  Q W=axisof(PV[p]);double cs=A.a[1]*W.a[1]+A.a[2]*W.a[2]+A.a[3]*W.a[3];res[k]=sqrt(2*fmax(0,1-cs));len[k]=d;
  int dd=d<99?d:12;tot+=log(pr+P->eps*pow(0.25,dd))+llr(A,W,P->s2a+P->s2b*dd);
  fuse(&v,&c);fl[x]=fl[p]=0;if(P->cool1)cool(&v,fl,P->cool1,1.0);}
 return tot;}
double coolx(F*f,const char*fl,int ns,double om){return cool(f,fl,ns,om);}
void mask(const F*f,char*fl,const Truth*T){memset(fl,0,LM*LM);for(int k=0;k<T->N;k++)fl[T->x[k]]=fl[T->y[k]]=1;(void)f;}
double flat(const F*f,const char*fl){double m=0;for(int p=0;p<f->L*f->L;p++){Q P=plaq(f,p);double d=fl[p]?fabs(P.a[0]):fabs(1-P.a[0]);if(d>m)m=d;}return m;}
int fsize(){return sizeof(F);}int tsize(){return sizeof(Truth);}
// adaptive-depth peeling: thr = certainty needed, om = outlier mass, depths H0..Hm step 2
double peel2(const F*f,const char*fl0,const Par*P0,int H0,double om,int*mate,double*nodes){initref();int L=f->L;F v=*f,g;char fl[LM*LM];memcpy(fl,fl0,L*L);Par P=*P0;int Hmax=P0->Hm;
 if(P.cool0)cool(&v,fl,P.cool0,1.0);double tot=0;static Cand C[65536];static double S[65536],M[65536];int pt[256];int H=H0;nops=0;
 for(;;){int n=0;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;if(!n)break;P.Hm=H;
  refcon(&g,L,pt,n,refh);score(&v,&g,pt,n,&P,S,C,nodes);
  double rs[256];for(int i=0;i<n;i++)rs[i]=om;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){double a=S[i*n+j],b=S[j*n+i];double m=a>b?a:b;M[i*n+j]=(i==j||m<-59)?0:exp(m)*0.5*(exp(a-m)+exp(b-m));rs[i]+=M[i*n+j];}
  // damped bipartite normalisation with an outlier slot
  double u[256];for(int i=0;i<n;i++)u[i]=1/sqrt(rs[i]);
  for(int it=0;it<20;it++){double w[256];for(int i=0;i<n;i++){w[i]=0;for(int j=0;j<n;j++)w[i]+=M[i*n+j]*u[j];w[i]+=om;}for(int i=0;i<n;i++)u[i]=sqrt(u[i]/w[i]);}
  typedef struct{double q;int i,j;} E;static E e[65536];int ne=0;double bs=-1;int bi=0,bj=1;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){if(M[i*n+j]<=0||S[i*n+j]<-59)continue;double c=M[i*n+j]*u[i]*u[j];double q=c*exp(C[i*n+j].best-C[i*n+j].z);
   if(P.temp>0)q=exp(log(q+1e-300)+P.temp*gs());if(q>bs){bs=q;bi=i;bj=j;}if(q>P.thr){e[ne].q=q;e[ne].i=i;e[ne].j=j;ne++;}}
  if(ne){ // insertion sort, few entries
   for(int a=1;a<ne;a++){E t=e[a];int b=a-1;while(b>=0&&e[b].q<t.q){e[b+1]=e[b];b--;}e[b+1]=t;}
   int done=0;for(int a=0;a<ne;a++){Cand*c=&C[e[a].i*n+e[a].j];if(!fl[c->x]||!fl[c->y])continue;
    if(done){Q A=dg(axisof(plaq(&v,c->x)));int p=c->x;for(int h=0;h<c->len;h++){A=hop(&v,0,p,c->path[h],A,0);p=nb(L,p,c->path[h]);}
     double s2=P.s2a+P.s2b*c->len;if(llr(A,axisof(plaq(&v,p)),s2)<log(2/s2)-6)continue;}
    tot+=c->best;mate[c->x]=c->y;mate[c->y]=c->x;fuse(&v,c);fl[c->x]=fl[c->y]=0;done++;}
   if(P.cool1)cool(&v,fl,P.cool1,1.0);H=H0;continue;}
  if(H<Hmax){H+=2;continue;}
  if(bs<=0){int bd=1e9;for(int i=0;i<n;i++)for(int j=0;j<i;j++){int a=abs(pt[i]/L-pt[j]/L),b=abs(pt[i]%L-pt[j]%L);if(a>L-a)a=L-a;if(b>L-b)b=L-b;if(a+b<bd){bd=a+b;bi=i;bj=j;}}
   mate[pt[bi]]=pt[bj];mate[pt[bj]]=pt[bi];fl[pt[bi]]=fl[pt[bj]]=0;tot-=60;cool(&v,fl,P.cool1+20,1.0);continue;}
  Cand*c=&C[bi*n+bj];tot+=c->best;mate[c->x]=c->y;mate[c->y]=c->x;fuse(&v,c);fl[c->x]=fl[c->y]=0;if(P.cool1)cool(&v,fl,P.cool1,1.0);H=H0;}
 return tot;}

// physical chain on the NOISY links: op k uses A_k = exp(rot dk) applied to W(x)^+ axis measured there; d = 2n tangent params about A0 (stored)
int gL=16;
void getops(int*n,int*x,int*y,int*len,signed char*pa){*n=nops;for(int k=0;k<nops;k++){x[k]=ops[k].x;len[k]=ops[k].len;memcpy(pa+24*k,ops[k].path,24);int p=x[k];for(int h=0;h<len[k];h++)p=nb(gL,p,ops[k].path[h]);y[k]=p;}}
static Q rotax(Q A,const double*d){ // A pure axis; move along two tangent directions
 double a[3]={A.a[1],A.a[2],A.a[3]};int m=fabs(a[0])<fabs(a[1])?(fabs(a[0])<fabs(a[2])?0:2):(fabs(a[1])<fabs(a[2])?1:2);double e[3]={0,0,0};e[m]=1;
 double u[3]={a[1]*e[2]-a[2]*e[1],a[2]*e[0]-a[0]*e[2],a[0]*e[1]-a[1]*e[0]};double n=1/sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);for(int i=0;i<3;i++)u[i]*=n;
 double w[3]={a[1]*u[2]-a[2]*u[1],a[2]*u[0]-a[0]*u[2],a[0]*u[1]-a[1]*u[0]};Q r={{0,0,0,0}};for(int i=0;i<3;i++)r.a[i+1]=a[i]+d[0]*u[i]+d[1]*w[i];return nrm(r);}
// A0: n axes (in/out: if init, filled with measured axes). out: 3*L*L curl vectors in global frame. g kept from init.
static Q gk[LM*LM];
void chain(const F*f,int n,const int*x,const int*len,const signed char*pa,double*A0,const double*d,int init,double*out){F v=*f;int L=f->L;
 for(int k=0;k<n;k++){int p=x[k];Q A;if(init){A=dg(axisof(plaq(&v,p)));for(int i=0;i<3;i++)A0[3*k+i]=A.a[i+1];}else{A.a[0]=0;for(int i=0;i<3;i++)A.a[i+1]=A0[3*k+i];A=rotax(nrm(A),d+2*k);}
  for(int h=0;h<len[k];h++){A=nrm(hop(&v,0,p,pa[24*k+h],A,1));p=nb(L,p,pa[24*k+h]);}}
 if(init){F c=v;char z[LM*LM];memset(z,0,sizeof z);cool(&c,z,60,1.6);Q o={{1,0,0,0}};gk[0]=o;for(int p=1;p<L*L;p++){int i=p/L,j=p%L;gk[p]=j?mul(gk[p-1],c.U[1][p-1]):mul(gk[p-L],c.U[0][p-L]);}}
 for(int p=0;p<L*L;p++){Q P=sand(gk[p],plaq(&v,p));for(int i=0;i<3;i++)out[3*p+i]=P.a[i+1]*(P.a[0]<0?-1:1);}}
static F cK;
// model V(A) = create(c; ops in reverse of peeling order); residual links c V+ U ; curl in the global frame of c
void chain2(const F*f,int n,const int*x,const int*len,const signed char*pa,double*A0,const double*d,int init,double*out){int L=f->L;F v;
 char z[LM*LM];memset(z,0,sizeof z);
 if(init==1){v=*f;for(int k=0;k<n;k++){int p=x[k];Q A=dg(axisof(plaq(&v,p)));for(int i=0;i<3;i++)A0[3*k+i]=-A.a[i+1];
   for(int h=0;h<len[k];h++){A=nrm(hop(&v,0,p,pa[24*k+h],A,1));p=nb(L,p,pa[24*k+h]);}}cool(&v,z,60,1.6);cK=v;}
 v=cK;for(int k=n-1;k>=0;k--){int p=x[k];Q A;A.a[0]=0;for(int i=0;i<3;i++)A.a[i+1]=A0[3*k+i];A=rotax(nrm(A),d+2*k);if(init==2)for(int i=0;i<3;i++)A0[3*k+i]=A.a[i+1];
  for(int h=0;h<len[k];h++){A=nrm(hop(&v,0,p,pa[24*k+h],A,1));p=nb(L,p,pa[24*k+h]);}}
 F r;r.L=L;for(int m=0;m<2;m++)for(int p=0;p<L*L;p++){Q e=mul(cK.U[m][p],mul(dg(v.U[m][p]),f->U[m][p]));if(e.a[0]*cK.U[m][p].a[0]+e.a[1]*cK.U[m][p].a[1]+e.a[2]*cK.U[m][p].a[2]+e.a[3]*cK.U[m][p].a[3]<0)for(int i=0;i<4;i++)e.a[i]=-e.a[i];r.U[m][p]=e;}
 if(init==2){cool(&r,z,60,1.6);F old=cK;cK=r;
   // frames of the labels move with c: relative gauge change
   Q G=mul(dg(old.U[0][0]),old.U[0][0]);(void)G;}
 if(init){F c=cK;Q o={{1,0,0,0}};gk[0]=o;for(int p=1;p<L*L;p++){int i=p/L,j=p%L;gk[p]=j?mul(gk[p-1],c.U[1][p-1]):mul(gk[p-L],c.U[0][p-L]);}}
 for(int p=0;p<L*L;p++){Q P=sand(gk[p],plaq(&r,p));for(int i=0;i<3;i++)out[3*p+i]=P.a[i+1]*(P.a[0]<0?-1:1);}}
// V(A) links as doubles [2][L*L][4]; init: also measure A0 and the trivial connection c from f
void model(const F*f,int n,const int*x,const int*len,const signed char*pa,double*A0,const double*d,int init,double*out){int L=f->L;F v;
 char z[LM*LM];memset(z,0,sizeof z);
 if(init){v=*f;char fl[LM*LM];memset(fl,0,sizeof fl);for(int k=0;k<n;k++){int p=x[k];fl[p]=1;for(int h=0;h<len[k];h++)p=nb(L,p,pa[24*k+h]);fl[p]=1;}
  cool(&v,fl,40,1.6);for(int k=0;k<n;k++){int p=x[k];fl[p]=0;Q A=dg(axisof(plaq(&v,p)));for(int i=0;i<3;i++)A0[3*k+i]=-A.a[i+1];
   for(int h=0;h<len[k];h++){A=nrm(hop(&v,0,p,pa[24*k+h],A,1));p=nb(L,p,pa[24*k+h]);}fl[p]=0;cool(&v,fl,10,1.6);}cool(&v,z,100,1.6);cK=v;}
 v=cK;for(int k=n-1;k>=0;k--){int p=x[k];Q A;A.a[0]=0;for(int i=0;i<3;i++)A.a[i+1]=A0[3*k+i];A=rotax(nrm(A),d+2*k);
  for(int h=0;h<len[k];h++){A=nrm(hop(&v,0,p,pa[24*k+h],A,1));p=nb(L,p,pa[24*k+h]);}}
 for(int m=0;m<2;m++)for(int p=0;p<L*L;p++)memcpy(out+4*(m*L*L+p),v.U[m][p].a,32);}
void links(const F*f,double*out){int L=f->L;for(int m=0;m<2;m++)for(int p=0;p<L*L;p++)memcpy(out+4*(m*L*L+p),f->U[m][p].a,32);}

double opprior(){double s=0;for(int k=0;k<nops;k++)s+=ops[k].pr;return s;}

static Cand CC[65536];static double SS[65536];
// one recycling step: features of the current (already cooled) state. returns n
int feats(F*v,const char*fl,const Par*P,int*pt,double*S,float*ft){initref();int L=v->L,n=0;F g;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;refcon(&g,L,pt,n,refh);wantft=1;score(v,&g,pt,n,P,SS,CC,0);wantft=0;
 memcpy(S,SS,8*n*n);memcpy(ft,FT,4*12*n*n);return n;}
// fuse the listed (i,j) of the last feats call in order, skipping those whose evidence was changed by an earlier one. ok[] out
void fuselist(F*v,char*fl,const Par*P,int n,const int*ij,int m,int*ok){int L=v->L;int done=0;for(int a=0;a<m;a++){int i=ij[2*a],j=ij[2*a+1];if(CC[j*n+i].best>CC[i*n+j].best){int t=i;i=j;j=t;}Cand*c=&CC[i*n+j];ok[a]=0;if(SS[i*n+j]<-59||!fl[c->x]||!fl[c->y])continue;
  if(done){Q A=dg(axisof(plaq(v,c->x)));int p=c->x;for(int h=0;h<c->len;h++){A=hop(v,0,p,c->path[h],A,0);p=nb(L,p,c->path[h]);}double s2=P->s2a+P->s2b*c->len;if(llr(A,axisof(plaq(v,p)),s2)<log(2/s2)-6)continue;}
  fuse(v,c);fl[c->x]=fl[c->y]=0;done++;ok[a]=1;nops=0;}
 if(done)cool(v,fl,P->cool1,1.0);}
int ccsize(int n){return n*n*(sizeof(Cand)+8);}
void getcc(int n,char*b){memcpy(b,CC,n*n*sizeof(Cand));memcpy(b+n*n*sizeof(Cand),SS,8*n*n);}
void setcc(int n,const char*b){memcpy(CC,b,n*n*sizeof(Cand));memcpy(SS,b+n*n*sizeof(Cand),8*n*n);}
// ---- neutral clusters with SU(2) (Haar) labels, clean links: N2 pairs and N3 triples (a flux that splits while diffusing)
void gen3(F*f,int L,int N2,int N3,int H,int*lab){f->L=L;Q one={{1,0,0,0}};for(int m=0;m<2;m++)for(int p=0;p<L*L;p++)f->U[m][p]=one;for(int p=0;p<L*L;p++)lab[p]=-1;
 for(int k=0;k<N2+N3;k++){int tri=k>=N2;signed char st[64],s2[64];int x,y,z;for(;;){x=nxt()%(L*L);y=x;for(int h=0;h<H;h++){st[h]=nxt()%4;y=nb(L,y,st[h]);}z=y;if(tri)for(int h=0;h<H;h++){s2[h]=nxt()%4;z=nb(L,z,s2[h]);}
   if(x!=y&&lab[x]<0&&lab[y]<0&&(!tri||(z!=x&&z!=y&&lab[z]<0)))break;}
  Q A=haar();int p=x;for(int h=0;h<H;h++){A=nrm(hop(f,0,p,st[h],A,1));p=nb(L,p,st[h]);}lab[x]=lab[y]=k;
  if(tri){A=haar();p=y;for(int h=0;h<H;h++){A=nrm(hop(f,0,p,s2[h],A,1));p=nb(L,p,s2[h]);}lab[z]=k;}}}
// returns merges as cluster ids in cl[]; exact matching with tolerance; depths 4..Hm
int cluster(const F*f,int Hm,int*cl,double*nodes){initref();int L=f->L;F v=*f,g;char fl[LM*LM];int id=0;for(int p=0;p<L*L;p++){fl[p]=fabs(1-plaq(&v,p).a[0])>1e-9;cl[p]=fl[p]?p:-1;}
 int H=4;for(;;){int pt[512],n=0;for(int p=0;p<L*L;p++)if(fl[p])pt[n++]=p;if(!n)return 0;refcon(&g,L,pt,n,refh);Q PV[LM*LM],PG[LM*LM];for(int p=0;p<L*L;p++){PV[p]=plaq(&v,p);PG[p]=plaq(&g,p);}
  int hit=0;for(int k=0;k<n&&!hit;k++){explore(&v,PV,&g,PG,pt[k],dg(PV[pt[k]]),dg(PG[pt[k]]),H,0);*nodes+=nn;
   for(int t=1;t<nn&&!hit;t++){int q=nd[t].p;if(!fl[q]||q==pt[k])continue;Q R=mul(dg(nd[t].A),PV[q]);int z=-1;if(1-R.a[0]<1e-9)z=-2;else for(int a=0;a<n;a++)if(pt[a]!=q&&pt[a]!=pt[k]&&fabs(R.a[0]-PV[pt[a]].a[0])<1e-9){z=pt[a];break;}
    if(z==-1)continue;Cand c;c.x=pt[k];c.y=q;c.len=nd[t].d;int u=t;while(nd[u].par>=0){c.path[nd[u].d-1]=nd[u].pd;u=nd[u].par;}nops=0;Q A=dg(PV[pt[k]]);int p=c.x;for(int h=0;h<c.len;h++){A=nrm(hop(&v,0,p,c.path[h],A,1));p=nb(L,p,c.path[h]);}
    int ca=cl[c.x],cb=cl[q];for(int p2=0;p2<L*L;p2++)if(cl[p2]==ca)cl[p2]=cb;fl[c.x]=0;if(z==-2)fl[q]=0;hit=1;(void)id;}}
  if(hit){H=4;continue;}if(H<Hm)H+=2;else return n;}}
