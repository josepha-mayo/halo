/* Direct O200k raw-text encoder. No corpus data or weights. Input: pinned,
   SHA-validated tokenizer.json, UTF-8 text; outputs: signed 32-bit token IDs. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdio.h>
#include <emmintrin.h>
typedef unsigned char byte;
typedef uint32_t U;
typedef uint64_t Q;
#define NV 199998
#define VLOG 19
#define HM (1u<<VLOG)
#define MISSING UINT32_MAX
#define NO __attribute__((noinline))
#define IN static inline __attribute__((always_inline))
#define unlikely(x) __builtin_expect(!!(x),0)
#define likely(x) __builtin_expect(!!(x),1)
enum {UP=1,LOW=2,LET=4,NUM=8,WS=16,NL=32,MARK=64};
typedef struct {Q sig; U id,n;} Rec;
typedef struct {
 Rec vocab[HM]; U atom[256],duo[65536]; U start[NV+1];
 byte spelling[4000000],width[NV],priority[446189]; U index[NV];
 byte cls[0x110000]; char special[21][40]; U slen[21];
} Model;
#define HOT 17
#define WIDE 18
typedef struct {Q sig; U a, n;} Small;
typedef struct {
 Small hot[1<<HOT]; struct {Q sig,hi;U ids[4];} medium[1<<18]; Small wide[1<<WIDE];
 U end, used; U ids[1<<21]; byte raw[1<<22];
 Q hit1,hit2,hit3,miss,look;
} Worker;
IN Q load8(const byte *s){Q x; memcpy(&x,s,8);return x;}
IN Q key(const byte *s,U n){
 if(n<=7)return (load8(s)&((1ull<<(8*n))-1))|(1ull<<(8*n));
 Q lo=load8(s),hi=load8(s+n-8);
 return lo^(hi*0xd1b54a32d192ed03ull)^((Q)n*0x9e3779b97f4a7c15ull);
}
IN Q hashq(Q k){return (k^(k>>32))*0x9e3779b97f4a7c15ull;}
IN U lookup(const Model *m,const byte *s,U n,Q k,Q hash){
 U b=hash>>(64-VLOG);
 while(1){
  Rec x=m->vocab[b];
  if(x.n==0)return MISSING;
  if(x.sig==k && x.n==n && (n<=7 || !memcmp(m->spelling+m->start[x.id],s,n)))return x.id;
  b=(b+1)&(HM-1);
 }
}
IN U word(const Model *m,const byte *s,U n){
 if(n==1)return m->atom[*s];
 if(n==2)return m->duo[s[0]*256+s[1]];
 if(n>128)return MISSING;
 Q k=key(s,n);
 return lookup(m,s,n,k,hashq(k));
}
static const byte *readstr(const byte *p,byte *out,U *n,byte inv[]){
 if(*p!='"')return NULL;
 ++p;
 U j=0;
 while(*p!='"'){
  U ch=*p++;
  if(ch=='\\')ch=*p++;
  else if(ch>=0xc0){ch=((ch&31)<<6)|(*p++&63);}
  if(j>=128||ch>=324)return NULL;
  out[j++]=inv[ch];
 }
 *n=j;return p+1;
}
/* This parser is only for the audited byte-exact model; wrapper checks the
   entire immutable byte string before passing it as a nul-terminated buffer. */
Model *build(const byte *src,const byte *classes){
 byte inv[324]={0}; U extra=256;
 for(U i=0;i<256;i++)inv[(i>=33&&i<=126)||(i>=161&&i<=172)||i>=174?i:extra++]=i;
 Model *m=calloc(1,sizeof(*m));if(!m)return NULL;
 memcpy(m->cls,classes,0x110000);
 const byte *p=src;
 for(U i=0;i<21;i++){
  p=(const byte*)strstr((const char*)p,"\"content\": \""); if(!p)goto fail;
  p+=12;const byte *q=(const byte*)strchr((const char*)p,'"');if(!q||q-p>=40)goto fail;
  m->slen[i]=q-p;memcpy(m->special[i],p,q-p);p=q+1;
 }
 p=(const byte*)strstr((const char*)p,"\"vocab\": {"); if(!p)goto fail;
 memset(m->duo,255,sizeof(m->duo));
 U pos=0;
 for(U i=0;i<NV;i++){
  p=(const byte*)strchr((const char*)p,'"');
  if(!i)p=(const byte*)strchr((const char*)p+7,'"');
  U n=0;byte *s=m->spelling+pos;
  p=readstr(p,s,&n,inv);if(!p||!n||pos+n+256>sizeof(m->spelling))goto fail;
  p+=2;U id=0;while(*p>='0'&&*p<='9')id=id*10+*p++-'0';
  if(id!=i)goto fail;
  m->start[i]=pos; m->width[i]=n;pos+=n;
  if(n==1)m->atom[*s]=i;
  if(n==2)m->duo[s[0]*256+s[1]]=i;
  Q k=key(s,n);U b=hashq(k)>>(64-VLOG);
  while(m->vocab[b].n)b=(b+1)&(HM-1);
  m->vocab[b]=(Rec){k,i,n};
 }
 m->start[NV]=pos;
 p=(const byte*)strstr((const char*)p,"\"merges\": [");if(!p)goto fail;p+=11;
 U rank=0;
 for(U id=256;id<NV;id++){
  m->index[id]=rank;
  const byte*sp=m->spelling+m->start[id];
  U n=m->width[id],count=0;
  /* Equal destination IDs contain one entry per legal split. Store
     the serialized tie order, not a guessed left-to-right tie rule. */
  while(rank<446189){
   const byte *st=p;byte buf[272]={0};U a=0,b=0;
   p=(const byte*)strchr((const char*)p,'"');if(!p)goto fail;
   p=readstr(p,buf,&a,inv);if(!p)goto fail;
   p=(const byte*)strchr((const char*)p,'"');if(!p)goto fail;
   p=readstr(p,buf+a,&b,inv);if(!p)goto fail;
   if(a+b!=n||memcmp(sp,buf,n)){p=st;break;}
   m->priority[rank++]=a;count++;
  }
  if(!count)goto fail;
 }
 if(rank!=446189)goto fail;
 return m;
fail:free(m);return NULL;
}
void destroy(void *x){free(x);}
Worker *worker(void){return calloc(1,sizeof(Worker));}

void mark4(const byte *p,U n,byte *seen) {
 U i=0;
 for(;i+16<=n;i+=16){
  __m128i v=_mm_loadu_si128((const __m128i*)(p+i));
  U mask=_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(v,_mm_set1_epi8((char)0xf8)),_mm_set1_epi8((char)0xf0)));
  while(mask){U k=i+__builtin_ctz(mask);mask&=mask-1;
   if(k+3<n&&p[k]<=244){U v=((p[k]&7)<<18)|((p[k+1]&63)<<12)|((p[k+2]&63)<<6)|(p[k+3]&63);if(v<0x110000)seen[v]=1;}
  }
 }
 for(;i+3<n;i++)if(p[i]>=240&&p[i]<=244){U v=((p[i]&7)<<18)|((p[i+1]&63)<<12)|((p[i+2]&63)<<6)|(p[i+3]&63);if(v<0x110000)seen[v]=1;}
}
int missing4(const byte *p,U n,byte *seen,U *added) {
 U count=0;
 U i=0;
 for(;i+16<=n;i+=16){
  __m128i v=_mm_loadu_si128((const __m128i*)(p+i));
  U mask=_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(v,_mm_set1_epi8((char)0xf8)),_mm_set1_epi8((char)0xf0)));
  while(mask){U k=i+__builtin_ctz(mask);mask&=mask-1;
   if(k+3<n&&p[k]<=244){U v=((p[k]&7)<<18)|((p[k+1]&63)<<12)|((p[k+2]&63)<<6)|(p[k+3]&63);if(v>=0x10000 && v<0x110000 && !seen[v]){seen[v]=127;added[count++]=v;}}
  }
 }
 for(;i+3<n;i++)if(p[i]>=240&&p[i]<=244){U v=((p[i]&7)<<18)|((p[i+1]&63)<<12)|((p[i+2]&63)<<6)|(p[i+3]&63);if(v>=0x10000 && v<0x110000 && !seen[v]){seen[v]=127;added[count++]=v;}}
 return count;
}
/* The verified model serializes merge ranks by ascending destination ID.
   Only ask the larger rank table when equal IDs and unequal split points
   compete. Equal-rank ties are always leftmost. */
static NO int earlier(const Model *m,U id,U a,U b){
 U k=m->index[id];while(m->priority[k]!=a&&m->priority[k]!=b)k++;
 return m->priority[k]==a;
}
static NO int token_miss(const Model*m,Worker*w,const byte *s,U n,U *out,Q sig,Q hash){
 const U idx=hash>>(64-WIDE);
 Small r=w->wide[idx];
 if(r.n==n&&r.sig==sig&&!memcmp(w->raw+r.a,s,n)){
  U count=w->ids[r.a];
  memcpy(out,w->ids+r.a+1,4*count);return count;
 }
 U one=lookup(m,s,n,sig,hash);
 if(one!=MISSING){*out=one;return 1;}
 if(n>1024)return -1;
 U off[1027],rank[1027];
 for(U j=0;j<n;j++){off[j]=j;out[j]=m->atom[s[j]];}
 off[n]=n;
 for(U j=0;j+1<n;j++)rank[j]=m->duo[256*s[j]+s[j+1]];
 rank[n-1]=MISSING; U len=n;
 while(len>1){
  U min=MISSING,win=0;
  for(U j=0;j+1<len;j++){
   U r=rank[j];
   if(r<min){min=r;win=j;}
   else if(unlikely(r==min&&r!=MISSING)){
    U a=off[j+1]-off[j],b=off[win+1]-off[win];
    if(a!=b&&earlier(m,r,a,b))win=j;
   }
  }
  if(min==MISSING)break;
  len--;
  out[win]=min;
  for(U j=win+1;j<len;j++){off[j]=off[j+1];out[j]=out[j+1];rank[j]=rank[j+1];}
  off[len]=n;
  if(win)rank[win-1]=word(m,s+off[win-1],off[win+1]-off[win-1]);
  if(win+1<len)rank[win]=word(m,s+off[win],off[win+2]-off[win]);
 }
 U at=w->end;
 if(at+n+1<(1<<21)){
  w->wide[idx]=(Small){sig,at,n};w->ids[at]=len;
  memcpy(w->raw+at,s,n);memcpy(w->ids+at+1,out,4*len);w->end+=n+1;
 }
 return len;
}

static NO int medium(const Model*m,Worker*w,const byte*s,U n,U *out,Q sig,Q hash){
 U ix=hash>>(64-18);
 __typeof__(w->medium[0])*p=w->medium+ix;
 if(n<=15){
  U l=(n-8)*8;
  Q lo=load8(s),hi=(load8(s+8)&((1ull<<l)-1))|(1ull<<l);
  if(p->sig==lo&&p->hi==hi){
   memcpy(out,p->ids,16);U k=out[3]>>20;out[3]&=0xfffff;return k;
  }
  int nout=token_miss(m,w,s,n,out,sig,hash);
  if(nout>0&&nout<=4){
   p->sig=lo;p->hi=hi;memset(p->ids,0,16);memcpy(p->ids,out,4*nout);p->ids[3]|=nout<<20;
  }
  return nout;
 }
 return token_miss(m,w,s,n,out,sig,hash);
}
IN int put(const Model*m,Worker*w,const byte *s,U n,U *out){

 Q sig=key(s,n), hash=hashq(sig);
 if(n>=8)return medium(m,w,s,n,out,sig,hash);
 Small *h=&w->hot[hash>>(64-HOT)];
 if(likely(h->sig==sig)){
  *out=h->a;out[1]=h->n;return 1+(h->n!=MISSING);
 }
 int len; if(n==1){*out=m->atom[*s];len=1;}else len=token_miss(m,w,s,n,out,sig,hash);
 if(len==1||len==2)*h=(Small){sig,*out,len==2?out[1]:MISSING};
 return len;
}
IN U getcp(const byte *p,U *len){
 U a=p[0];
 if(a<128){*len=1;return a;}
 if(a<224){*len=2;return ((a&31)<<6)|(p[1]&63);}
 if(a<240){*len=3;return ((a&15)<<12)|((p[1]&63)<<6)|(p[2]&63);}
 *len=4;return ((a&7)<<18)|((p[1]&63)<<12)|((p[2]&63)<<6)|(p[3]&63);
}
static _Thread_local const byte *supplement;
IN U cls(const Model *m,const byte *p,U *len){U cp=getcp(p,len);return cp<65536?m->cls[cp]:supplement[cp];}
IN U suffix(const byte *p,const byte *end){
 if(end-p<2||p[0]!='\'')return 0;
 U ch=p[1]|32;
 if(ch=='s'||ch=='t'||ch=='m'||ch=='d')return 2;
 if(end-p<3)return 0;
 U next=p[2]|32;
 if((ch=='r'||ch=='v')&&next=='e')return 3;
 if(ch=='l'&&next=='l')return 3;
 if(p[1]==0xc5&&p[2]==0xbf)return 3;
 return 0;
}
static NO U scan_slow(const Model *m,const byte *p,const byte *end){
 const byte *q=p;
 U d=0,first=cls(m,p,&d),l;
 if(!(first&(NL|LET|NUM))&&p+d<end&&(cls(m,p+d,&l)&(UP|LOW)))q=p+d;
 if(cls(m,q,&l)&(UP|LOW)){
  /* The first regex alternative requires a lowercase-compatible
     character after its greedy uppercase-compatible run. Lm/Lo and
     marks belong to both classes: backtrack to the last such character
     if an uppercase-only tail would otherwise swallow it. */
  const byte *dual=(q!=p&&(first&MARK))?p+d:NULL;
  while(q<end){
   U kind=cls(m,q,&l);if(!(kind&UP))break;
   q+=l;if(kind&LOW)dual=q;
  }
  if(q<end&&(cls(m,q,&l)&LOW)){
   do{q+=l;}while(q<end&&(cls(m,q,&l)&LOW));
  }else if(dual)q=dual;
  q+=suffix(q,end);return q-p;
 }
 if(first&NUM){q+=d;for(U i=1;i<3&&q<end&&(cls(m,q,&l)&NUM);i++)q+=l;return q-p;}
 if(*q==' '&&q+1<end&&!(cls(m,q+1,&l)&(WS|LET|NUM)))q++;
 if(!(cls(m,q,&l)&(WS|LET|NUM))){
  do{q+=l;}while(q<end&&!(cls(m,q,&l)&(WS|LET|NUM)));
  while(q<end&&(*q=='\n'||*q=='\r'||*q=='/'))q++;
  return q-p;
 }
 const byte *lastnl=NULL,*prev=p;
 while(q<end&&(cls(m,q,&l)&WS)){prev=q;q+=l;if(q[-1]=='\n'||q[-1]=='\r')lastnl=q;}
 if(lastnl)return lastnl-p;
 if(q!=end&&prev>p)return prev-p;
 return q-p;
}

IN U scan(const Model *m,const byte *p,const byte *end){
 if(end-p>=17){
  const byte *s=p+(*p==' ');
  if((U)((*s|32)-'a')<=25){
   __m128i v=_mm_loadu_si128((const __m128i*)s);
   __m128i ok=_mm_cmpgt_epi8(_mm_set1_epi8((char)(26-128)),_mm_sub_epi8(_mm_or_si128(v,_mm_set1_epi8(32)),_mm_set1_epi8((char)('a'+128))));
   U any=0xffff^_mm_movemask_epi8(ok);
   U low=_mm_movemask_epi8(_mm_slli_epi16(v,2));
   U bits=any|((low+low)&~low&0xffff);
   if(bits){U n=__builtin_ctz(bits);if(s[n]<128)return n+(s!=p)+(s[n]=='\''?suffix(s+n,end):0);}
  }
  if(*p=='.'||*p==','||*p==')'||*p==':'||*p=='!'||*p=='?'){
   if(p[1]==' '||(U)(p[1]-'0')<=9)return 1;
  }
  if((U)(*p-'0')<=9&&p[1]<128&&p[2]<128)return 1+((U)(p[1]-'0')<=9)*(1+((U)(p[2]-'0')<=9));
 }
 return scan_slow(m,p,end);
}

#ifdef __AVX512BW__
typedef unsigned char V __attribute__((vector_size(64),aligned(1),may_alias));
typedef char SV __attribute__((vector_size(64)));
IN Q eqm(V v,V t){return __builtin_ia32_ucmpb512_mask((SV)v,(SV)t,0,-1ull);}
IN Q ltm(V v,V t){return __builtin_ia32_ucmpb512_mask((SV)v,(SV)t,1,-1ull);}
IN Q stops_at(const byte *p){
 V v=*(const V*)p;V zero={0};
 Q letters=ltm((v|32)-'a',zero+26);
 Q lower=eqm(v&32,zero+32);
 Q space=eqm(v,zero+' ');
 Q punctuation=eqm(v,zero+'.')|eqm(v,zero+',')|eqm(v,zero+':')|eqm(v,zero+';')|eqm(v,zero+'?')|eqm(v,zero+'!');
 Q good=letters|(space&(letters>>1))|(punctuation&(space>>1));
 Q boundary=(~letters|((lower&letters)<<1&~lower))&~1ull;
 return boundary & (good & ~(good+1));
}
#endif
static int plain(const Model *m,Worker*w,const byte*p,const byte*end,U *out,U cap){
 U j=0;
 while(p<end&&j<cap){
#ifdef __AVX512BW__
  if(end-p>=64){
   Q mask=stops_at(p);
   const byte*base=p;
   while(mask){
    U r=__builtin_ctzll(mask);mask&=mask-1;
    U n=base+r-p;
    int cnt=put(m,w,p,n,out+j);if(unlikely(cnt<1))return -1;
    j+=cnt;p=base+r;
    if(j>=cap)return cap;
   }
  }
#endif
  U n=scan(m,p,end);if(unlikely(!n||n>(U)(end-p)))return -1;
  int cnt=put(m,w,p,n,out+j);if(unlikely(cnt<1))return -1;
  j+=cnt;p+=n;
 }
 return j>cap?cap:j;
}
static NO int special(const Model *m,Worker*w,const byte*p,const byte*end,U *out,U cap){
 U j=0;const byte *a=p;
 while(a<end&&j<cap){
  const byte *q=memchr(a,'<',end-a);if(!q)break;
  a=q+1;
  if(a<end&&a[0]=='|')for(U i=0;i<21;i++){
   U n=m->slen[i];if((U)(end-q)>=n&&!memcmp(q,m->special[i],n)){
    int z=plain(m,w,p,q,out+j,cap-j);if(z<0)return -1;j+=z;
    if(j<cap)out[j++]=199998+i;
    p=a=q+n;break;
   }
  }
 }
 if(j==cap)return j;
 int z=plain(m,w,p,end,out+j,cap-j);
 return z<0?-1:(int)j+z;
}
int encode(const Model*m,Worker*w,const byte *src,const U *offs,U n,U *out,U *dest,U cap,const byte *extra){
 supplement=extra;
 U k=0;dest[0]=0;
 for(U i=0;i<n;i++){
  const byte *p=src+offs[i],*end=src+offs[i+1];
  if(end==p)return -(int)i-1;
  int len=memchr(p,'<',end-p)?special(m,w,p,end,out+k,cap):plain(m,w,p,end,out+k,cap);
  if(len<1)return -(int)i-1;
  k+=len;if((U)len<cap)out[k++]=200002;
  dest[i+1]=k;
 }
 return k;
}

/* Fixed-batch BFD for raw text. Each length bucket and each available
   capacity use an ordered queue. Exact TRL tie order. */
int pack(const U *const *tokens,const U *lengths,U n,U maxlen,U *flat,U *foff,U *lens,U *loff, U k, U j){
 if(maxlen>4096||maxlen==0||n>1000)return -1;
 int first[4097],last[4097],next[1001],bin[1001],tail[1001],chain[1001];
 int ready[4097],back[4097],link[1001];
 Q map[65]={0};
 int nb=0;
 memset(first,-1,sizeof(first));memset(ready,-1,sizeof(ready));
 for(U i=0;i<n;i++){
  U len=lengths[i];if(!len||len>maxlen)return -1;
  if(first[len]<0)first[len]=i;else next[last[len]]=i;
  last[len]=i;next[i]=-1;
 }
 for(U len=maxlen;len;len--)for(int i=first[len];i>=0;i=next[i]){
  U w=len>>6;Q bits=map[w]&(~0ull<<(len&63));
  while(!bits&&w<(maxlen>>6))bits=map[++w];
  U cap;int b;
  if(bits){
   cap=(w<<6)+__builtin_ctzll(bits);
   b=ready[cap];ready[cap]=link[b];
   if(ready[cap]<0)map[w]&=~(1ull<<(cap&63));
   chain[tail[b]]=i;tail[b]=i;
  }else{cap=maxlen;b=nb++;bin[b]=i;tail[b]=i;}
  chain[i]=-1;cap-=len;
  if(cap){
   if(ready[cap]<0){map[cap>>6]|=1ull<<(cap&63);ready[cap]=b;}
   else link[back[cap]]=b;
   back[cap]=b;link[b]=-1;
  }
 }
 foff[0]=k;loff[0]=j;
 for(int b=0;b<nb;b++){
  for(int i=bin[b];i>=0;i=chain[i]){
   U len=lengths[i];
   memcpy(flat+k,tokens[i],4ull*len);k+=len;lens[j++]=len;
  }
  foff[b+1]=k;loff[b+1]=j;
 }
 return nb;
}
/* PLAIN v1, required strings or one all-present definition run.
   Arrow validates UTF-8 before any text reaches the split routine. */
int flatten_page(const byte *p,U size,U n,U nullable,byte *target,U *out,U start){
 const byte *end=p+size;
 if(nullable){
  U def=0;if(size<5)return -1;
  memcpy(&def,p,4);p+=4;
  if(def<2||def>6||def>(U)(end-p))return -1;
  U val=0;
  for(U i=0;i<def-1;i++){
   if(!!(p[i]&128)!=(i+2<def))return -1;
   if(i==4&&(p[i]&0xf0))return -1;
   val|=(p[i]&127u)<<(7*i);
  }
  if(val!=n*2||p[def-1]!=1)return -1;
  p+=def;
 }
 U pos=start;
 for(U i=0;i<n;i++){
  U width=0;if(end-p<4)return -1;
  memcpy(&width,p,4);p+=4;
  if(!width||width>(U)(end-p))return -1;
  out[i]=pos;
  memcpy(target+pos,p,width);pos+=width;p+=width;
 }
 if(p!=end)return -1;
 out[n]=pos;return pos;
}

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <emmintrin.h>
typedef unsigned char B;
typedef unsigned int U;
typedef uint64_t Q;
#define inl static inline __attribute__((always_inline))
/* Decode a raw Snappy block. The caller supplies the exact size, not a guess.
   Final slice and extended length tags deliberately use the bounded path. */
int snapp(const B *src, U size, B *dst, U expected) {
 const B *p=src, *end=src+size; B *o=dst,*limit=dst+expected;
 U expanded=0, b=0;
 do { if(p==end||b>28 ||(b==28&&*p>15))return -1;
      expanded|=(*p&127u)<<b; b+=7;
 }while(*p++&128);
 if(expanded!=expected)return -1;
 typedef struct{B length,advance;uint16_t add;U mask;} Tag;
 Tag tags[256];
 for(unsigned i=0;i<256;i++) {
   switch(i&3){
    case 0: tags[i]=(Tag){1+i/4,2+i/4,0,0};break;
    case 1: tags[i]=(Tag){4+((i>>2)&7),2,(i&224)<<3,255};break;
    case 2: tags[i]=(Tag){1+i/4,3,0,65535};break;
    case 3: tags[i]=(Tag){255,5,0,0};break;
   }
 }
 while(p<end) {
   while(end-p>=18 && limit-o>=16){
    U bits;memcpy(&bits,p,4);
    Tag tag=tags[bits&255];
    U len=tag.length;
    if(__builtin_expect(len>16,0))break;
    U off=tag.add+((bits>>8)&tag.mask);
    if(__builtin_expect((bits&3)!=0 && (off<len||off>o-dst),0))break;
    const B *from=(bits&3)?o-off:p+1;
    __m128i v=_mm_loadu_si128((const __m128i*)from);
    _mm_storeu_si128((__m128i*)o,v);
    o+=len;p+=tag.advance;
   }
   if(p==end)break;
   U code=*p++,n=(code>>2)+1,t=code&3;
   if(!t){
    if(n>60){
     U width=n-60;
     if(end-p<width)return -1;
     n=0;for(U k=0;k<width;k++)n|=(U)*p++<<(8*k);
     if(n==0xffffffffu)return -1;
     n++;
    }
    if(n>end-p||n>limit-o)return -1;
    memcpy(o,p,n);p+=n;o+=n;
   }else{
    U off;
    if(t==1){
     if(p==end)return -1;
     off=(*p++)+((code&224u)<<3);
     n=4+((code>>2)&7);
    }else if(t==2){
     if(end-p<2)return -1;
     off=p[0]+(p[1]<<8);p+=2;
    }else{
     if(end-p<4)return -1;
     memcpy(&off,p,4);p+=4;
    }
    if(!off||off>o-dst||n>limit-o)return -1;
    const B *from=o-off;
    if(off>=n)memcpy(o,from,n);
    else for(U i=0;i<n;i++)o[i]=from[i];
    o+=n;
   }
 }
 return o==limit ? 0 : -1;
}

