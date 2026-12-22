// itto-tts: an AVX2 inference engine for Gapiring Edge v2 (the Kyutai Pocket TTS architecture).
// The int8 weights are used as released; int8 products are accumulated in 32 bits, so nothing saturates.
// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define INL static inline __attribute__((always_inline))
#define NL 6
#ifndef PFD
#define PFD 1536
#endif
#define D 1024
#define NH 16
#define HD 64
#define MD 512
#define MH 8
#define CTX 250
#define MIN(a, b) ((a) < (b) ? (a) : (b))
typedef struct {
    int K, N, P;
    const int8_t *w;
    const float *s, *b;
} Lin;
typedef struct {
    int K, N;
    const float *w;
} FL;

/* ---- thread pool: chunks are claimed dynamically, so a thread descheduled on a busy host does not stall the rest ---- */
typedef void (*Fn)(void *, int);
typedef struct {
    int n;
    pthread_t th[16];
    _Atomic uint64_t tick;
    _Atomic int done;
    Fn fn;
    void *arg;
    int nc;
    int stop, sleep;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} Pool;
static int grab(Pool *p) {
    uint64_t t = atomic_load(&p->tick);
    for (;;) {
        int i = (int)(t & 0xffff), nc = (int)(t >> 16 & 0xffff);
        if (i >= nc) return -1;
        if (atomic_compare_exchange_weak(&p->tick, &t, t + 1)) return i;
    }
}
static void work(Pool *p) {
    int i;
    while ((i = grab(p)) >= 0) {
        p->fn(p->arg, i);
        atomic_fetch_add(&p->done, 1);
    }
}
static void *worker(void *a) {
    Pool *p = a;
    uint64_t seen = 0;
    for (;;) {
        int spin = 0;
        while ((atomic_load(&p->tick) >> 32) == seen && !p->stop) {
            if (++spin < 3000)
                _mm_pause();
            else {
                pthread_mutex_lock(&p->mu);
                p->sleep++;
                while ((atomic_load(&p->tick) >> 32) == seen && !p->stop) pthread_cond_wait(&p->cv, &p->mu);
                p->sleep--;
                pthread_mutex_unlock(&p->mu);
            }
        }
        if (p->stop) return 0;
        seen = atomic_load(&p->tick) >> 32;
        work(p);
    }
}
static Pool *pool_new(int n) {
    n = n < 1 ? 1 : MIN(n, 16);
    Pool *p = calloc(1, sizeof *p);
    p->n = n;
    pthread_mutex_init(&p->mu, 0);
    pthread_cond_init(&p->cv, 0);
    for (int i = 1; i < n; i++) pthread_create(&p->th[i], 0, worker, p);
    return p;
}
static void pool_free(Pool *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n; i++) pthread_join(p->th[i], 0);
    free(p);
}
static void par(Pool *p, Fn fn, void *arg, int nc) {
    if (p->n < 2 || nc < 2) {
        for (int i = 0; i < nc; i++) fn(arg, i);
        return;
    }
    p->fn = fn;
    p->arg = arg;
    atomic_store(&p->done, 0);
    uint64_t g = (atomic_load(&p->tick) >> 32) + 1;
    atomic_store(&p->tick, (g & 0xffffffffu) << 32 | (uint64_t)nc << 16);
    pthread_mutex_lock(&p->mu);
    if (p->sleep) pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    work(p);
    int s = 0;
    while (atomic_load(&p->done) < nc) {
        if (++s < 20000)
            _mm_pause();
        else
            sched_yield();
    }
}

/* ---- int8 GEMM ---- */
INL __m256i ld16(const int8_t *p) { return _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)p)); }
INL void kern(int m, int K, const int16_t *a, int lda, const int8_t *w, const float *as, const float *s, const float *b, float *y,
              int ldy, int pf) {
    __m256i c[3][4];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < 4; j++) c[i][j] = _mm256_setzero_si256();
    for (int k = 0; k < K; k += 16, w += 64) {
        if (pf) _mm_prefetch((const char *)w + PFD, _MM_HINT_T0);
        for (int j = 0; j < 4; j++) {
            __m256i v = ld16(w + 16 * j);
            for (int i = 0; i < m; i++)
                c[i][j] = _mm256_add_epi32(c[i][j], _mm256_madd_epi16(v, _mm256_loadu_si256((const __m256i *)(a + i * lda + k))));
        }
    }
    __m128 S = _mm_load_ps(s), B = _mm_load_ps(b);
    for (int i = 0; i < m; i++) {
        __m256i p = _mm256_hadd_epi32(_mm256_hadd_epi32(c[i][0], c[i][1]), _mm256_hadd_epi32(c[i][2], c[i][3]));
        __m128 r = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)));
        _mm_storeu_ps(y + i * ldy, _mm_fmadd_ps(r, _mm_mul_ps(S, _mm_set1_ps(as[i])), B));
    }
}
static void quant(const float *x, int n, int16_t *q, float *sc) {
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        lo = _mm256_min_ps(lo, v);
        hi = _mm256_max_ps(hi, v);
    }
    float l[8], h[8];
    _mm256_storeu_ps(l, lo);
    _mm256_storeu_ps(h, hi);
    for (int i = 1; i < 8; i++) {
        if (l[i] < l[0]) l[0] = l[i];
        if (h[i] > h[0]) h[0] = h[i];
    }
    float s = (h[0] - l[0]) / 255.f;
    if (s <= 0) s = 1;
    *sc = s;
    int z = (int)lrintf(-l[0] / s);
    __m256 iv = _mm256_set1_ps(1 / s);
    __m256i a = _mm256_set1_epi32(-z), b = _mm256_set1_epi32(255 - z);
    for (int i = 0; i < n; i += 16) {
        __m256i u = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), iv)),
                v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), iv));
        u = _mm256_min_epi32(_mm256_max_epi32(u, a), b);
        v = _mm256_min_epi32(_mm256_max_epi32(v, a), b);
        _mm256_storeu_si256((__m256i *)(q + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(u, v), 0xd8));
    }
}
typedef struct {
    const Lin *l;
    const int16_t *q;
    const float *sc;
    float *y;
    int T, ldy, step;
} LJ;
static void lin_c(void *a_, int c) {
    LJ *a = a_;
    const Lin *l = a->l;
    int K = l->K;
    for (int p = c * a->step; p < MIN((c + 1) * a->step, l->P / 4); p++) {
        const int8_t *w = l->w + (size_t)p * 4 * K;
        const float *s = l->s + 4 * p, *b = l->b + 4 * p;
        float t[12];
        int last = (p * 4 + 4 > l->N);
        for (int i = 0; i < a->T;) {
            int r = a->T - i, m = r == 4 ? 2 : MIN(r, 3);
            const int16_t *q = a->q + (size_t)i * K;
            float *y = last ? t : a->y + (size_t)i * a->ldy + 4 * p;
            int ly = last ? 4 : a->ldy;
            if (m == 3)
                kern(3, K, q, K, w, a->sc + i, s, b, y, ly, 0);
            else if (m == 2)
                kern(2, K, q, K, w, a->sc + i, s, b, y, ly, i == 0);
            else
                kern(1, K, q, K, w, a->sc + i, s, b, y, ly, i == 0);
            if (last)
                for (int j = 0; j < m; j++)
                    for (int n = 0; n < l->N - 4 * p; n++) a->y[(size_t)(i + j) * a->ldy + 4 * p + n] = t[4 * j + n];
            i += m;
        }
    }
}
typedef struct {
    const float *x;
    int16_t *q;
    float *sc;
    int K, ldx;
} QJ;
static void quant_c(void *a_, int c) {
    QJ *a = a_;
    quant(a->x + (size_t)c * a->ldx, a->K, a->q + (size_t)c * a->K, a->sc + c);
}
static void linear(Pool *p, const Lin *l, const float *x, int ldx, int T, float *y, int ldy, int16_t *q) {
    float sc[T];
    QJ qj = {x, q, sc, l->K, ldx};
    if (T >= 8)
        par(p, quant_c, &qj, T);
    else
        for (int i = 0; i < T; i++) quant_c(&qj, i);
    LJ j = {l, q, sc, y, T, ldy, 0};
    int np = l->P / 4, nc = (size_t)T * l->K * l->N < 100000 ? 1 : MIN(p->n * 3, np);
    j.step = (np + nc - 1) / nc;
    par(p, lin_c, &j, (np + j.step - 1) / j.step);
}

/* ---- vector math ---- */
INL __m256 vexp(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    static const float c[] = {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f};
    for (int i = 0; i < 7; i++) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c[i]));
    return _mm256_mul_ps(
        p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}
static void gelu(float *x, int n) {
    __m256 one = _mm256_set1_ps(1);
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i), c = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
        __m256 u =
            _mm256_mul_ps(_mm256_set1_ps(-2 * 0.7978845834732056f), _mm256_fmadd_ps(c, _mm256_set1_ps(0.044714998453855515f), v));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, vexp(u))));
    }
}
static void silu(float *x, int n) {
    __m256 one = _mm256_set1_ps(1), z = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, vexp(_mm256_sub_ps(z, v)))));
    }
}
static void elu(const float *x, float *y, int n) {
    __m256 one = _mm256_set1_ps(1), z = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i), m = _mm256_cmp_ps(v, z, _CMP_GT_OQ);
        if (_mm256_movemask_ps(m) == 255) {
            _mm256_storeu_ps(y + i, v);
            continue;
        }
        _mm256_storeu_ps(y + i, _mm256_blendv_ps(_mm256_sub_ps(vexp(v), one), v, m));
    }
}
INL float hs(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_hadd_ps(a, a);
    return _mm_cvtss_f32(_mm_hadd_ps(a, a));
}
static void lnorm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(x + i));
    __m256 m = _mm256_set1_ps(hs(s) / n);
    s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_sub_ps(_mm256_loadu_ps(x + i), m);
        s = _mm256_fmadd_ps(v, v, s);
    }
    __m256 r = _mm256_set1_ps(1 / sqrtf(hs(s) / n + eps));
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), m), r);
        if (w) v = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + i), _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(y + i, v);
    }
}

/* ---- attention: KV fp16, [h][pos][64]; q: [T][..], result y: [T][H*64] ---- */
static float FR[32];
static void ropen(float *x, int H, int pos) {
    float c[64], s[64];
    for (int i = 0; i < 32; i++) {
        c[2 * i] = c[2 * i + 1] = cosf(pos * FR[i]);
        s[2 * i] = s[2 * i + 1] = sinf(pos * FR[i]);
    }
    for (int h = 0; h < H; h++)
        for (int i = 0; i < 64; i += 8) {
            __m256 v = _mm256_loadu_ps(x + 64 * h + i);
            _mm256_storeu_ps(x + 64 * h + i, _mm256_addsub_ps(_mm256_mul_ps(v, _mm256_loadu_ps(c + i)),
                                                              _mm256_mul_ps(_mm256_permute_ps(v, 0xb1), _mm256_loadu_ps(s + i))));
        }
}
static void st16(uint16_t *d, const float *x) {
    for (int i = 0; i < 64; i += 8) _mm_storeu_si128((__m128i *)(d + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), 0));
}
static void att1(const float *q, const uint16_t *k, const uint16_t *v, int lo, int n, float *y) { // positions lo..n-1
    float sb[n + 8];
    __m256 Q[8];
    for (int i = 0; i < 8; i++) Q[i] = _mm256_loadu_ps(q + 8 * i);
    float mx = -1e30f;
    for (int p = lo; p < n; p++) {
        const uint16_t *kp = k + 64 * (size_t)p;
        __m256 a = _mm256_setzero_ps(), b = a;
        for (int i = 0; i < 8; i += 2) {
            a = _mm256_fmadd_ps(Q[i], _mm256_cvtph_ps(_mm_loadu_si128((__m128i *)(kp + 8 * i))), a);
            b = _mm256_fmadd_ps(Q[i + 1], _mm256_cvtph_ps(_mm_loadu_si128((__m128i *)(kp + 8 * i + 8))), b);
        }
        float s = hs(_mm256_add_ps(a, b)) * .125f;
        sb[p] = s;
        if (s > mx) mx = s;
    }
    float sum = 0;
    __m256 M = _mm256_set1_ps(mx), S = _mm256_setzero_ps();
    int p = lo;
    for (; p + 8 <= n; p += 8) {
        __m256 e = vexp(_mm256_sub_ps(_mm256_loadu_ps(sb + p), M));
        _mm256_storeu_ps(sb + p, e);
        S = _mm256_add_ps(S, e);
    }
    sum = hs(S);
    for (; p < n; p++) {
        sb[p] = expf(sb[p] - mx);
        sum += sb[p];
    }
    __m256 Y[8];
    for (int i = 0; i < 8; i++) Y[i] = _mm256_setzero_ps();
    float iv = 1 / sum;
    for (p = lo; p < n; p++) {
        float w = sb[p] * iv;
        if (w < 1e-7f) continue;
        __m256 W = _mm256_set1_ps(w);
        const uint16_t *vp = v + 64 * (size_t)p;
        for (int i = 0; i < 8; i++) Y[i] = _mm256_fmadd_ps(W, _mm256_cvtph_ps(_mm_loadu_si128((__m128i *)(vp + 8 * i))), Y[i]);
    }
    for (int i = 0; i < 8; i++) _mm256_storeu_ps(y + 8 * i, Y[i]);
}

/* ---- fp32 GEMM: C[T][N] += A[T][K] * panel; any lda (a convolution is a GEMM over overlapping rows) ---- */
INL void fk(int m, int K, const float *a, int lda, const float *w, float *c, int ldc) {
    __m256 x[6][2];
    for (int i = 0; i < m; i++) {
        x[i][0] = _mm256_loadu_ps(c + (size_t)i * ldc);
        x[i][1] = _mm256_loadu_ps(c + (size_t)i * ldc + 8);
    }
    for (int k = 0; k < K; k++, w += 16) {
        __m256 u = _mm256_load_ps(w), v = _mm256_load_ps(w + 8);
        for (int i = 0; i < m; i++) {
            __m256 b = _mm256_broadcast_ss(a + (size_t)i * lda + k);
            x[i][0] = _mm256_fmadd_ps(b, u, x[i][0]);
            x[i][1] = _mm256_fmadd_ps(b, v, x[i][1]);
        }
    }
    for (int i = 0; i < m; i++) {
        _mm256_storeu_ps(c + (size_t)i * ldc, x[i][0]);
        _mm256_storeu_ps(c + (size_t)i * ldc + 8, x[i][1]);
    }
}
#define KC 384

static void panel(const FL *f, int p, int T, const float *A, int lda, float *C, int ldc) {
    C += 16 * p;
    for (int kb = 0; kb < f->K; kb += KC) {
        int K = MIN(KC, f->K - kb);
        const float *w = f->w + ((size_t)p * f->K + kb) * 16;
        int i = 0;
        for (; i + 6 <= T; i += 6) fk(6, K, A + (size_t)i * lda + kb, lda, w, C + (size_t)i * ldc, ldc);
        const float *a = A + (size_t)i * lda + kb;
        float *c = C + (size_t)i * ldc;
        switch (T - i) {
        case 5:
            fk(5, K, a, lda, w, c, ldc);
            break;
        case 4:
            fk(4, K, a, lda, w, c, ldc);
            break;
        case 3:
            fk(3, K, a, lda, w, c, ldc);
            break;
        case 2:
            fk(2, K, a, lda, w, c, ldc);
            break;
        case 1:
            fk(1, K, a, lda, w, c, ldc);
        }
    }
}
typedef struct {
    const FL *f;
    const float *A;
    float *C;
    int T, lda, ldc, half, step;
} FJ;
static void fj_c(void *a_, int c) {
    FJ *a = a_;
    int np = a->half ? a->half : a->f->N / 16;
    for (int p = c * a->step; p < MIN(np, (c + 1) * a->step); p++) {
        panel(a->f, p, a->T, a->A, a->lda, a->C, a->ldc);
        if (a->half) panel(a->f, p + a->half, a->T, a->A, a->lda, a->C, a->ldc);
    }
}
static void fgemm(Pool *p, const FL *f, int T, const float *A, int lda, float *C, int ldc, int half) {
    FJ j = {f, A, C, T, lda, ldc, half, 1};
    int np = half ? half : f->N / 16, nc = MIN(np, p->n * 3);
    j.step = (np + nc - 1) / nc;
    par(p, fj_c, &j, (np + j.step - 1) / j.step);
}

/* ---- model ---- */
typedef struct {
    const float *n1w, *n1b, *ls1, *n2w, *n2b, *ls2;
    Lin in, out, l1, l2;
} Layer;
typedef struct {
    const float *w, *b;
    Lin mod, m0, m2;
} Res;
typedef struct {
    Pool *pm, *pd;
    Lin inl, eos;
    const float *bos, *onw, *onb;
    Layer L[NL];
    const float *te;
    Lin fi, fc, fmod, fo;
    Res R[6];
    const float *std, *mean;
    const float *op, *dw;
    Layer ML[2];
    FL c0, ct[3], ra[3], rb[3];
    const float *c0b, *ctb[3], *rab[3], *rbb[3], *cf, *cfb;
    const uint16_t *emb;
    void *map;
    size_t sz;
    void *scr[16];
    size_t ssz[16];
} Eng;
static void *big(size_t n) {
    void *p = 0;
    n = (n + (2 << 20) - 1) >> 21 << 21;
    if (posix_memalign(&p, 2 << 20, n)) abort();
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}
static void *S(Eng *e, int i, size_t n) {
    if (e->ssz[i] < n) {
        free(e->scr[i]);
        n += n / 4;
        e->scr[i] = big(n);
        e->ssz[i] = n;
    }
    return e->scr[i];
}
typedef struct {
    int cap, pos;
    uint16_t *kv;
} State; // kv [NL][2][NH][cap][64]
static const uint8_t *W0, *W;
static const void *tk(size_t n) {
    W = W0 + ((W - W0 + 63) / 64) * 64;
    const void *r = W;
    W += n;
    return r;
}
static const float *tf(size_t n) { return tk(4 * n); }
static Lin tl(int K, int N) {
    Lin l;
    l.K = K;
    l.N = N;
    l.P = (N + 3) / 4 * 4;
    l.w = tk((size_t)K * l.P);
    l.s = tf(l.P);
    l.b = tf(l.P);
    return l;
}
static FL tfl(int K, int N) {
    FL f = {K, N, tf((size_t)K * N)};
    return f;
}
int itts_cpu_ok(void) { // AVX2 + FMA + F16C, and the OS saves the YMM registers
    unsigned a, b, c, d, lo, hi;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    unsigned need = 1u << 12 | 1u << 27 | 1u << 28 | 1u << 29; // FMA, OSXSAVE, AVX, F16C
    if ((c & need) != need) return 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6) != 6 || !__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return b >> 5 & 1;
}
void *itts_open(const char *path, int tm, int td) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    fstat(fd, &st);
    Eng *e = calloc(1, sizeof *e);
    e->sz = st.st_size;
    e->map = big(e->sz);
    for (size_t o = 0; o < e->sz;) {
        ssize_t r = read(fd, (char *)e->map + o, e->sz - o);
        if (r <= 0) {
            close(fd);
            return 0;
        }
        o += r;
    }
    close(fd);
    if (memcmp(e->map, "ITTS1", 5)) return 0;
    for (int i = 0; i < 32; i++) FR[i] = expf(-18.42068099975586f / 64 * i);
    W0 = e->map;
    W = W0 + 64;
    e->pm = pool_new(tm);
    e->pd = pool_new(td);
    e->inl = tl(32, D);
    e->bos = tf(32);
    for (int i = 0; i < NL; i++) {
        Layer *l = e->L + i;
        l->n1w = tf(D);
        l->n1b = tf(D);
        l->in = tl(D, 3 * D);
        l->out = tl(D, D);
        l->n2w = tf(D);
        l->n2b = tf(D);
        l->l1 = tl(D, 4 * D);
        l->l2 = tl(4 * D, D);
    }
    e->onw = tf(D);
    e->onb = tf(D);
    e->eos = tl(D, 1);
    e->te = tf(512);
    e->fi = tl(32, 512);
    e->fc = tl(D, 512);
    for (int i = 0; i < 6; i++) {
        Res *r = e->R + i;
        r->mod = tl(512, 1536);
        r->w = tf(512);
        r->b = tf(512);
        r->m0 = tl(512, 512);
        r->m2 = tl(512, 512);
    }
    e->fmod = tl(512, 1024);
    e->fo = tl(512, 32);
    e->std = tf(32);
    e->mean = tf(32);
    e->op = tf(32 * 512);
    e->dw = tf(32 * 512);
    for (int i = 0; i < 2; i++) {
        Layer *l = e->ML + i;
        l->n1w = tf(MD);
        l->n1b = tf(MD);
        l->in = tl(MD, 3 * MD);
        l->out = tl(MD, MD);
        l->ls1 = tf(MD);
        l->n2w = tf(MD);
        l->n2b = tf(MD);
        l->l1 = tl(MD, 4 * MD);
        l->l2 = tl(4 * MD, MD);
        l->ls2 = tf(MD);
    }
    e->c0 = tfl(7 * 512, 512);
    e->c0b = tf(512);
    static const int ci[] = {512, 256, 128}, s[] = {6, 5, 4};
    for (int i = 0; i < 3; i++) {
        int o = ci[i] / 2;
        e->ct[i] = tfl(ci[i], 2 * s[i] * o);
        e->ctb[i] = tf(o);
        e->ra[i] = tfl(3 * o, o / 2);
        e->rab[i] = tf(o / 2);
        e->rb[i] = tfl(o / 2, o);
        e->rbb[i] = tf(o);
    }
    e->cf = tf(192);
    e->cfb = tf(1);
    e->emb = tk(4040 * 1024 * 2);
    if ((size_t)(W - W0) != e->sz) return 0;
    return e;
}
void itts_close(void *e_) {
    Eng *e = e_;
    pool_free(e->pm);
    pool_free(e->pd);
    free(e->map);
    for (int i = 0; i < 16; i++) free(e->scr[i]);
    free(e);
}
void *itts_state(int cap) {
    State *s = calloc(1, sizeof *s);
    s->cap = cap;
    if (posix_memalign((void **)&s->kv, 64, (size_t)NL * 2 * NH * cap * 64 * 2)) return 0;
    return s;
}
void itts_state_free(void *s) {
    free(((State *)s)->kv);
    free(s);
}
static uint16_t *kvp(State *s, int l, int v, int h) { return s->kv + (((size_t)l * 2 + v) * NH + h) * s->cap * 64; }
void itts_state_copy(void *d_, void *s_) {
    State *d = d_, *s = s_;
    d->pos = s->pos;
    for (int l = 0; l < NL; l++)
        for (int v = 0; v < 2; v++)
            for (int h = 0; h < NH; h++) memcpy(kvp(d, l, v, h), kvp(s, l, v, h), (size_t)s->pos * 128);
}
int itts_pos(void *s) { return ((State *)s)->pos; }

typedef struct {
    State **st;
    int l, B, T;
    float *qkv, *y;
} AJ; // B sequences of T tokens each
static void rope_c(void *a_, int r) {
    AJ *a = a_;
    State *s = a->st[r / a->T];
    int t = r % a->T, pos = s->pos + t;
    float *x = a->qkv + (size_t)r * 3 * D;
    ropen(x, 2 * NH, pos);
    for (int h = 0; h < NH; h++) {
        st16(kvp(s, a->l, 0, h) + 64 * (size_t)pos, x + D + 64 * h);
        st16(kvp(s, a->l, 1, h) + 64 * (size_t)pos, x + 2 * D + 64 * h);
    }
}
static void att_c(void *a_, int c) {
    AJ *a = a_;
    int b = c / NH, h = c % NH;
    State *s = a->st[b];
    for (int t = 0; t < a->T; t++) {
        size_t r = (size_t)b * a->T + t;
        att1(a->qkv + r * 3 * D + 64 * h, kvp(s, a->l, 0, h), kvp(s, a->l, 1, h), 0, s->pos + t + 1, a->y + r * D + 64 * h);
    }
}
static void addv(float *x, const float *y, const float *s, int n) {
    if (s)
        for (int i = 0; i < n; i++) x[i] += y[i] * s[i];
    else
        for (int i = 0; i < n; i++) x[i] += y[i];
}
static void body(Eng *e, State **st, int B, int T, float *x) {
    int R = B * T;
    float *h = S(e, 0, (size_t)R * 4 * D * 4), *q3 = S(e, 1, (size_t)R * 3 * D * 4);
    int16_t *q = S(e, 2, (size_t)R * 4 * D * 2);
    for (int l = 0; l < NL; l++) {
        Layer *L = e->L + l;
        for (int i = 0; i < R; i++) lnorm(x + (size_t)i * D, L->n1w, L->n1b, h + (size_t)i * D, D, 1e-5f);
        linear(e->pm, &L->in, h, D, R, q3, 3 * D, q);
        AJ a = {st, l, B, T, q3, h};
        if (R > 8)
            par(e->pm, rope_c, &a, R);
        else
            for (int i = 0; i < R; i++) rope_c(&a, i);
        par(e->pm, att_c, &a, B * NH);
        linear(e->pm, &L->out, h, D, R, q3, D, q);
        for (int i = 0; i < R; i++) addv(x + (size_t)i * D, q3 + (size_t)i * D, 0, D);
        for (int i = 0; i < R; i++) lnorm(x + (size_t)i * D, L->n2w, L->n2b, q3 + (size_t)i * D, D, 1e-5f);
        linear(e->pm, &L->l1, q3, D, R, h, 4 * D, q);
        gelu(h, R * 4 * D);
        linear(e->pm, &L->l2, h, 4 * D, R, q3, D, q);
        for (int i = 0; i < R; i++) addv(x + (size_t)i * D, q3 + (size_t)i * D, 0, D);
    }
    for (int b = 0; b < B; b++) st[b]->pos += T;
}
int itts_prefill(void *e_, void *s_, const float *emb, int T) {
    State *s = s_;
    if (s->pos + T > s->cap) return -1;
    float *x = aligned_alloc(64, (size_t)T * D * 4);
    memcpy(x, emb, (size_t)T * D * 4);
    body(e_, &s, 1, T, x);
    free(x);
    return 0;
}
int itts_prefill_ids(void *e_, void *s_, const int64_t *ids, int T) {
    Eng *e = e_;
    float *x = aligned_alloc(64, (size_t)T * D * 4);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i += 8)
            _mm256_store_ps(x + (size_t)t * D + i,
                            _mm256_cvtph_ps(_mm_loadu_si128((__m128i *)(e->emb + (size_t)ids[t] * D + i))));
    int r = itts_prefill(e, s_, x, T);
    free(x);
    return r;
}
static void flow(Eng *e, int B, const float *c, const float *noise, float *out) {
    Pool *p = e->pm;
    float x[B * 512], k[B * 512], m[B * 1536], h[B * 512], g[B * 512];
    int16_t q[B * D];
    linear(p, &e->fi, noise, 32, B, x, 512, q);
    linear(p, &e->fc, c, D, B, k, 512, q);
    for (int b = 0; b < B; b++) addv(k + b * 512, e->te, 0, 512);
    silu(k, B * 512);
    for (int i = 0; i <= 6; i++) {
        int L = i == 6;
        Res *r = e->R + i;
        int w = L ? 1024 : 1536;
        linear(p, L ? &e->fmod : &r->mod, k, 512, B, m, w, q);
        for (int b = 0; b < B; b++) {
            float *H = h + b * 512, *M = m + b * w;
            lnorm(x + b * 512, L ? 0 : r->w, L ? 0 : r->b, H, 512, 1e-6f);
            for (int j = 0; j < 512; j++) H[j] = H[j] * (1 + M[512 + j]) + M[j];
        }
        if (L) {
            linear(p, &e->fo, h, 512, B, out, 32, q);
            break;
        }
        linear(p, &r->m0, h, 512, B, g, 512, q);
        silu(g, B * 512);
        linear(p, &r->m2, g, 512, B, h, 512, q);
        for (int b = 0; b < B; b++) addv(x + b * 512, h + b * 512, m + b * w + 1024, 512);
    }
    for (int i = 0; i < B * 32; i++) out[i] += noise[i];
}
// one step for B streams: seq[B][32] (NaN = BOS) -> latent[B][32], eos[B]
int itts_step(void *e_, void **st, int B, const float *seq, const float *noise, float *lat, float *eos, float *cond) {
    Eng *e = e_;
    if (B > 32) return -1;
    for (int b = 0; b < B; b++)
        if (((State *)st[b])->pos >= ((State *)st[b])->cap) return -1;
    float *x = aligned_alloc(64, (size_t)B * D * 4 * 2), *c = x + B * D;
    int16_t q[B * D];
    float s[B * 32];
    for (int i = 0; i < B * 32; i++) s[i] = isnan(seq[i]) ? e->bos[i % 32] : seq[i];
    linear(e->pm, &e->inl, s, 32, B, x, D, q);
    body(e, (State **)st, B, 1, x);
    for (int b = 0; b < B; b++) lnorm(x + b * D, e->onw, e->onb, c + b * D, D, 1e-5f);
    linear(e->pm, &e->eos, c, D, B, eos, 1, q);
    if (lat) flow(e, B, c, noise, lat);
    if (cond) memcpy(cond, c, (size_t)B * D * 4);
    free(x);
    return 0;
}

/* ---- mimi decoder ---- */
typedef struct {
    int pos, mt;
    float up[16 * 512];
    uint16_t *kv;
    float c0[6 * 512], ctp[3][6 * 256], rp[3][2 * 256], fp[2 * 64];
} MS; // kv [2][2][8][CTX+cap][64], sliding
#define MCAP 1024
void *itts_mstate(void) {
    MS *s = aligned_alloc(64, (sizeof(MS) + 63) / 64 * 64);
    memset(s, 0, sizeof *s);
    if (posix_memalign((void **)&s->kv, 64, (size_t)4 * MH * MCAP * 128)) return 0;
    return s;
}
void itts_mstate_free(void *s) {
    free(((MS *)s)->kv);
    free(s);
}
typedef struct {
    MS *s;
    int l, T;
    float *qkv, *y;
} MJ;
static uint16_t *mk(MS *s, int l, int v, int h) { return s->kv + (size_t)((l * 2 + v) * MH + h) * MCAP * 64; }
static void matt_c(void *a_, int h) {
    MJ *a = a_;
    for (int t = 0; t < a->T; t++) {
        int n = a->s->mt + t + 1;
        att1(a->qkv + (size_t)t * 3 * MD + 64 * h, mk(a->s, a->l, 0, h), mk(a->s, a->l, 1, h), n > CTX ? n - CTX : 0, n,
             a->y + (size_t)t * MD + 64 * h);
    }
}
typedef struct {
    const float *x;
    float *y;
    int C;
} EJ;
static void elu_c(void *a_, int c) {
    EJ *a = a_;
    elu(a->x + (size_t)c * a->C, a->y + (size_t)c * a->C, a->C);
}
static void pelu(Pool *p, const float *x, float *y, int n) {
    EJ j = {x, y, 4096};
    int c = n / 4096;
    if (p->n > 1 && c > 1)
        par(p, elu_c, &j, c);
    else
        c = 0;
    elu(x + c * 4096, y + c * 4096, n - c * 4096);
}
static void fillb(float *y, int T, int N, const float *b) {
    for (int t = 0; t < T; t++) memcpy(y + (size_t)t * N, b, 4 * N);
}
// upsampling + residual block: x[T][2o] (after ELU) -> y[T*s][o] (after ELU)
static void stage(Eng *e, MS *M, int i, int T, const float *x, float *y, float *tmp) {
    static const int ss[] = {6, 5, 4};
    int s = ss[i], o = 256 >> i, L = T * s;
    Pool *p = e->pd;
    float *z = tmp, *u = z + (size_t)(L + s) * o, *v = u + (size_t)(L + 2) * o; // z: transposed conv. (+s tail)
    memcpy(z, M->ctp[i], 4 * s * o);
    memset(z + s * o, 0, (size_t)L * o * 4);
    fgemm(p, e->ct + i, T, x, 2 * o, z, s * o, s * o / 16);
    memcpy(M->ctp[i], z + (size_t)L * o, 4 * s * o);
    for (int t = 0; t < L; t++) addv(z + (size_t)t * o, e->ctb[i], 0, o);
    memcpy(u, M->rp[i], 8 * o);
    pelu(p, z, u + 2 * o, L * o);
    memcpy(M->rp[i], u + (size_t)L * o, 8 * o);
    fillb(v, L, o / 2, e->rab[i]);
    fgemm(p, e->ra + i, L, u, o, v, o / 2, 0);
    pelu(p, v, v, L * o / 2);
    for (int t = 0; t < L; t++) {
        float *Z = z + (size_t)t * o;
        const float *b = e->rbb[i];
        for (int j = 0; j < o; j++) Z[j] += b[j];
    }
    fgemm(p, e->rb + i, L, v, o / 2, z, o, 0);
    pelu(p, z, y, L * o);
}
#define SEG 48
int itts_decode(void *e_, void *s_, const float *lat, int n, float *audio) {
    Eng *e = e_;
    MS *s = s_;
    if (n < 1 || n > 32) return -1;
    int T = 16 * n;
    Pool *p = e->pd;
    float *x = S(e, 3, (size_t)(T + 6) * MD * 4), *X = x + 6 * MD, *h = S(e, 4, (size_t)T * 4 * MD * 4),
          *q3 = S(e, 5, (size_t)T * 3 * MD * 4);
    int16_t *q = S(e, 6, (size_t)T * 4 * MD * 2);
    memcpy(X, s->up, sizeof s->up);
    memset(X + 16 * MD, 0, (size_t)(T - 16) * MD * 4);
    for (int t = 0; t < n; t++) {
        float c[512] = {0};
        for (int k = 0; k < 32; k++) {
            float a = lat[t * 32 + k] * e->std[k] + e->mean[k];
            const float *w = e->op + k * 512;
            for (int i = 0; i < 512; i++) c[i] += a * w[i];
        }
        float *nx = s->up;
        if (t == n - 1) memset(nx, 0, sizeof s->up);
        for (int j = 0; j < 32; j++) {
            const float *w = e->dw + j * 512;
            float *y = (t == n - 1 && j >= 16) ? nx + (j - 16) * 512 : X + (size_t)(t * 16 + j) * 512;
            for (int i = 0; i < 512; i++) y[i] += c[i] * w[i];
        }
    }
    if (s->mt + T > MCAP) {
        int k = CTX - 1, o = s->mt - k;
        for (int i = 0; i < 4 * MH; i++) {
            uint16_t *b = s->kv + (size_t)i * MCAP * 64;
            memmove(b, b + (size_t)o * 64, (size_t)k * 128);
        }
        s->mt = k;
    }
    for (int l = 0; l < 2; l++) {
        Layer *L = e->ML + l;
        for (int t = 0; t < T; t++) lnorm(X + (size_t)t * MD, L->n1w, L->n1b, h + (size_t)t * MD, MD, 1e-5f);
        linear(p, &L->in, h, MD, T, q3, 3 * MD, q);
        for (int t = 0; t < T; t++) {
            float *r = q3 + (size_t)t * 3 * MD;
            ropen(r, 2 * MH, s->pos + t);
            for (int k = 0; k < MH; k++) {
                st16(mk(s, l, 0, k) + 64 * (size_t)(s->mt + t), r + MD + 64 * k);
                st16(mk(s, l, 1, k) + 64 * (size_t)(s->mt + t), r + 2 * MD + 64 * k);
            }
        }
        MJ a = {s, l, T, q3, h};
        par(p, matt_c, &a, MH);
        linear(p, &L->out, h, MD, T, q3, MD, q);
        for (int t = 0; t < T; t++) addv(X + (size_t)t * MD, q3 + (size_t)t * MD, L->ls1, MD);
        for (int t = 0; t < T; t++) lnorm(X + (size_t)t * MD, L->n2w, L->n2b, q3 + (size_t)t * MD, MD, 1e-5f);
        linear(p, &L->l1, q3, MD, T, h, 4 * MD, q);
        gelu(h, T * 4 * MD);
        linear(p, &L->l2, h, 4 * MD, T, q3, MD, q);
        for (int t = 0; t < T; t++) addv(X + (size_t)t * MD, q3 + (size_t)t * MD, L->ls2, MD);
    }
    s->mt += T;
    s->pos += T;
    memcpy(x, s->c0, sizeof s->c0);
    memcpy(s->c0, x + (size_t)T * MD, sizeof s->c0);
    fillb(h, T, MD, e->c0b);
    fgemm(p, &e->c0, T, x, MD, h, MD, 0);
    pelu(p, h, h, T * MD);
    size_t tz = ((size_t)6 * T + 12) * 256 * 3 + 4096, t2 = (size_t)(SEG * 20 + 16) * 64 * 4 + 4096;
    float *tmp = S(e, 7, (tz > t2 ? tz : t2) * 4), *a = S(e, 8, (size_t)6 * T * 256 * 4), *b = S(e, 9, SEG * 5 * 128 * 4),
          *c = S(e, 10, (SEG * 20 + 2) * 64 * 4);
    stage(e, s, 0, T, h, a, tmp);
    for (int g = 0; g < 6 * T; g += SEG) {
        stage(e, s, 1, SEG, a + (size_t)g * 256, b, tmp);
        memcpy(c, s->fp, sizeof s->fp);
        stage(e, s, 2, SEG * 5, b, c + 128, tmp);
        int L = SEG * 20;
        memcpy(s->fp, c + (size_t)L * 64, sizeof s->fp);
        for (int t = 0; t < L; t++) {
            __m256 v = _mm256_setzero_ps(), w = v;
            const float *r = c + (size_t)t * 64;
            for (int i = 0; i < 192; i += 16) {
                v = _mm256_fmadd_ps(_mm256_loadu_ps(r + i), _mm256_load_ps(e->cf + i), v);
                w = _mm256_fmadd_ps(_mm256_loadu_ps(r + i + 8), _mm256_load_ps(e->cf + i + 8), w);
            }
            *audio++ = hs(_mm256_add_ps(v, w)) + e->cfb[0];
        }
    }
    return 0;
}
