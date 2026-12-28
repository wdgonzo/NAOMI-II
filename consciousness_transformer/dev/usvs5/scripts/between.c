// what stands between two words of one side of one quality.   between PAIRS < text > OUT     PAIRS: a line a word, "word group group ..." ; prints: first \t second \t what stands between (up to 3 words, commas kept)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#define H (1<<18)
typedef struct{char w[32];int n;int g[24];}W; static W*t[H]; static char tok[8][32]; static W*id[8]; static long pos=0;
static unsigned h(const char*s){unsigned x=5381;while(*s)x=x*33^(unsigned char)*s++;return x&(H-1);}
static W*find(const char*s){for(unsigned i=h(s);t[i];i=(i+1)&(H-1))if(!strcmp(t[i]->w,s))return t[i];return 0;}
static void push(const char*s){int k=pos&7;strncpy(tok[k],s,31);tok[k][31]=0;id[k]=isalpha((unsigned char)s[0])?find(s):0;
 if(id[k])for(int d=1;d<=4&&d<=pos;d++){int j=(pos-d)&7;if(tok[j][0]=='.')break;if(id[j]&&id[j]!=id[k]){int ok=0;for(int a=0;a<id[k]->n&&!ok;a++)for(int b=0;b<id[j]->n;b++)if(id[k]->g[a]==id[j]->g[b]){ok=1;break;}
  if(ok){printf("%s\t%s\t",tok[j],tok[k]);for(int e=d-1;e>0;e--)printf("%s%s",tok[(pos-e)&7],e>1?" ":"");putchar('\n');}break;}} pos++;}
int main(int c,char**v){FILE*f=fopen(v[1],"r");char l[4096];while(fgets(l,4096,f)){W*w=calloc(1,sizeof(W));char*s=strtok(l," \n");strncpy(w->w,s,31);while((s=strtok(0," \n"))&&w->n<24)w->g[w->n++]=atoi(s);unsigned i=h(w->w);while(t[i])i=(i+1)&(H-1);t[i]=w;}
 char b[32];int n=0,x;while((x=getchar_unlocked())!=EOF){if(isalpha(x)||(x=='-'&&n)){if(n<31)b[n++]=tolower(x);}else{if(x=='\''||x==0xE2){continue;}if(n){b[n]=0;push(b);n=0;}if(x==','||x==';'||x=='('){char q[2]={x,0};push(q);}else if(x=='.'||x=='!'||x=='?'||x=='\n'||x==':')push(".");}}return 0;}
