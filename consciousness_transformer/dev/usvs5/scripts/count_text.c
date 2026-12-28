// Reads text on stdin and counts, for every thing, in how many sentences each word stands beside it.   count_text WORDS THINGS OUT < text
// WORDS: one word a line.   THINGS: "surface form <tab> number", a form may hold up to four words and stand on several lines.   OUT: uint32 sentences[things], then uint32 counts[things][words]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint64_t h; int32_t v, next; } E;
typedef struct { E *e; uint64_t m; int32_t *more, *val; int n, cap; } T;
static uint64_t hs(const char *s, int n, uint64_t h) { for (int i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ULL; return h; }
static const uint64_t H0 = 1469598103934665603ULL;
static void init(T *t, int bits) { t->m = (1ULL << bits) - 1; t->e = calloc(t->m + 1, sizeof(E)); t->n = 1; t->cap = 1 << 20; t->more = calloc(t->cap, 4); t->val = calloc(t->cap, 4); }
static void put(T *t, uint64_t h, int v) {
    uint64_t i = h & t->m; while (t->e[i].next && t->e[i].h != h) i = (i + 1) & t->m;
    if (t->n == t->cap) { t->cap *= 2; t->more = realloc(t->more, 4L * t->cap); t->val = realloc(t->val, 4L * t->cap); }
    t->e[i].h = h; t->val[t->n] = v; t->more[t->n] = t->e[i].next; t->e[i].next = t->n++; }
static int get(T *t, uint64_t h) { uint64_t i = h & t->m; while (t->e[i].next) { if (t->e[i].h == h) return t->e[i].next; i = (i + 1) & t->m; } return 0; }
#define MAX 100            // a "sentence" longer than this is a list or a table and says nothing of one thing
static char w[MAX][64]; static int len[MAX], nw; static T W, G; static uint32_t *C, *N; static int F, X; static uint32_t *sw, *sg, stamp;
static void flush(void) {
    static int f[MAX], g[MAX * 40]; int nf = 0, ng = 0;
    if (nw > 2 && nw < MAX) {
        stamp++;
        for (int i = 0; i < nw; i++) {
            int k = get(&W, hs(w[i], len[i], H0)); if (k && sw[W.val[k]] != stamp) { sw[W.val[k]] = stamp; f[nf++] = W.val[k]; }
            uint64_t h = H0;
            for (int j = i; j < nw && j < i + 4; j++) {
                if (j > i) h = hs(" ", 1, h);
                h = hs(w[j], len[j], h);
                for (int k2 = get(&G, h); k2; k2 = G.more[k2]) if (sg[G.val[k2]] != stamp) { sg[G.val[k2]] = stamp; if (ng < MAX * 40) g[ng++] = G.val[k2]; }
            }
        }
        for (int a = 0; a < ng; a++) { N[g[a]]++; uint32_t *r = C + (size_t)g[a] * F; for (int b = 0; b < nf; b++) r[f[b]]++; }
    }
    nw = 0; }
int main(int c, char **v) {
    char l[4096]; FILE *f = fopen(v[1], "r"); init(&W, 20); init(&G, 22);
    while (fgets(l, sizeof l, f)) { l[strcspn(l, "\n")] = 0; put(&W, hs(l, strlen(l), H0), F++); } fclose(f);
    f = fopen(v[2], "r"); while (fgets(l, sizeof l, f)) { char *t = strchr(l, '\t'); *t = 0; int k = atoi(t + 1); if (k >= X) X = k + 1; put(&G, hs(l, strlen(l), H0), k); } fclose(f);
    C = calloc((size_t)X * F, 4); N = calloc(X, 4); sw = calloc(F, 4); sg = calloc(X, 4); if (!C) return 1;
    static char b[1 << 22]; size_t n; int k = 0; uint64_t all = 0;
    while ((n = fread(b, 1, sizeof b, stdin))) for (size_t i = 0; i < n; i++) {
        unsigned char ch = b[i]; int in = (ch >= 'a' && ch <= 'z') || ch >= 128 || (ch == '-' && k); if (ch >= 'A' && ch <= 'Z') { ch += 32; in = 1; }
        if (in) { if (k < 63) w[nw][k++] = ch; }
        else {
            if (k) { while (k && w[nw][k - 1] == '-') k--; if (k) { len[nw] = k; all++; if (nw < MAX - 1) nw++; } k = 0; }
            if (ch == '.' || ch == '!' || ch == '?' || ch == '\n') flush();
        } }
    flush(); f = fopen(v[3], "wb"); fwrite(N, 4, X, f); for (int i = 0; i < X; i++) fwrite(C + (size_t)i * F, 4, F, f); fclose(f);
    fprintf(stderr, "%llu words, %d things, %d words beside them\n", (unsigned long long)all, X, F); return 0; }
