#include <stdlib.h>
#include <math.h>
typedef struct{float s;int y;float v;char on,own;}H;       /* own: reached by nothing but "a kind of" (on = 2), which does not fade */
static void up(H*h,int i){while(i&&h[(i-1)/2].s<h[i].s){H t=h[i];h[i]=h[(i-1)/2];h[(i-1)/2]=t;i=(i-1)/2;}}
static void dn(H*h,int n,int i){for(;;){int l=2*i+1,m=i;if(l<n&&h[l].s>h[m].s)m=l;if(l+1<n&&h[l+1].s>h[m].s)m=l+1;if(m==i)return;H t=h[i];h[i]=h[m];h[m]=t;i=m;}}
/* for every x of xs: strongest way to each part; out as rows; returns how many values, or -1 if cap is too small */
long walk(int n,const int*ptr,const int*to,const float*w,const char*on,const float*own,const int*axis,const float*sign,int m,const int*xs,float small,long cap,long*optr,int*oc,float*ov){
 int*seen=calloc(n,4),*pos=calloc(n,4);int hc=1<<16;H*h=malloc(hc*sizeof(H));long k=0;
 for(int q=0;q<m;q++){int x=xs[q],nh=0;optr[q]=k;long k0=k;h[nh++]=(H){1,x,1,1,1};
  while(nh){H t=h[0];h[0]=h[--nh];dn(h,nh,0);if(seen[t.y]==q+1)continue;seen[t.y]=q+1;
   float val=t.v*sign[t.y]*own[t.y];int a=axis[t.y];
   if(fabsf(val)>=0.01f){if(pos[a]>k0&&pos[a]<=k&&oc[pos[a]-1]==a){if(fabsf(val)>fabsf(ov[pos[a]-1]))ov[pos[a]-1]=val;}else{if(k>=cap){k=-1;goto end;}oc[k]=a;ov[k]=val;pos[a]=++k;}}
   if(!t.on)continue;
   for(int e=ptr[t.y];e<ptr[t.y+1];e++){char kin=t.own&&on[e]==2;float v=kin?t.v:t.v*w[e];if(seen[to[e]]==q+1||fabsf(v)<small)continue;if(nh==hc){hc*=2;h=realloc(h,hc*sizeof(H));}h[nh++]=(H){fabsf(v),to[e],v,on[e],kin};up(h,nh-1);}}
 }
 optr[m]=k;end:free(seen);free(pos);free(h);return k;}
