#ifndef NN
#define NN
#include <cblas.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#ifdef NN_DOUBLE
  typedef double nn_real;
  #define NN_CBLAS_GEMM cblas_dgemm
  #define NN_CBLAS_GEMV cblas_dgemv
  #define NN_CBLAS_AXPY cblas_daxpy
  #define NN_CBLAS_SCAL cblas_dscal
  #define NN_CBLAS_GER  cblas_dger
  #define NN_EXP(x)     exp(x)
  #define NN_SQRT(x)    sqrt(x)
  #define NN_LOG(x)     log(x)
  #define NN_FABS(x)    fabs(x)
  #define NN_REAL_C(x)  (x)
#else
  typedef float nn_real;
  #define NN_CBLAS_GEMM cblas_sgemm
  #define NN_CBLAS_GEMV cblas_sgemv
  #define NN_CBLAS_AXPY cblas_saxpy
  #define NN_CBLAS_SCAL cblas_sscal
  #define NN_CBLAS_GER  cblas_sger
  #define NN_EXP(x)     expf(x)
  #define NN_SQRT(x)    sqrtf(x)
  #define NN_LOG(x)     logf(x)
  #define NN_FABS(x)    fabsf(x)
  #define NN_REAL_C(x)  (x##f)
#endif

#define mat_at(m, i, j) (m).s[(j)+(i)*((m).stride)]
#define nnInput(nn) (nn).acts[0]
#define nnOutput(nn) (nn).acts[(nn).l]

typedef struct {
  size_t rows, cols, stride;
  nn_real *s;
} Mat;

typedef enum {
  NN_ACT_SIGMOID = 0,
  NN_ACT_RELU    = 1,
} nnAct;

typedef enum {
  NN_LOSS_MSE        = 0,
  NN_LOSS_SOFTMAX_CE = 1,
} nnLoss;

struct nn__Workspace;

typedef struct {
  size_t l;     // number of weight layers (= number of layer sizes - 1)
  Mat *weights;
  Mat *biases;
  Mat *acts;
  nnAct act;
  nnLoss loss;
  struct nn__Workspace *ws;
} nNet;

Mat matAlloc(size_t rows, size_t cols);
void matFree(Mat m);
Mat matRow(Mat m, size_t i);
void printMat(Mat m);
void matSum(Mat dest, Mat a);
void matProd(Mat dest, Mat a, Mat b);   // dest = a*b (naive)
void matFill(Mat m, nn_real x);
void matRand(Mat a, nn_real min, nn_real max);
void matSig(Mat m);
void matCopy(Mat dst, Mat src);
Mat matSlice(Mat m, size_t n, size_t i); // n rows starting at row i
void shuffleRows(Mat m);
Mat combineCols(Mat a, Mat b);
size_t matArgmax(Mat row);

nNet nnAlloc(size_t *layers, size_t l);
nNet nnAllocEx(size_t *layers, size_t l, nnAct act, nnLoss loss);
void nnFree(nNet nn);
void nnPrint(nNet n);
void nnRand(nNet n);
void nnForward(nNet n);
void nnForwardBatch(nNet nn, Mat in, Mat out);
// Reference (slow, simple) backprop. Fills ng with the mean gradient of nnCost.
void nnBackprop(nNet nn, nNet ng, Mat in, Mat out);
// Batched, multithreaded BLAS+AVX2 backprop. Fills ng with the mean gradient and returns the cost.
double nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out);
// Mini-batch step over `data` = [inputs | outputs] (one sample per row).
// Uses O(N) index permutation + parallel gather; does NOT mutate `data`. Returns the batch cost.
double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter);
void nnLearn(nNet nn, nNet ng, double r);
void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter);
void nnNull(nNet nn);
double nnCost(nNet n, Mat in, Mat out);
bool nnSave(nNet nn, FILE *out);
bool nnLoad(FILE *in, nNet *out);

nn_real sig(nn_real a);
void getT(double *ss);

void matProd_t(Mat dest, Mat a, Mat b); // dest = a*b (BLAS)
void matSum_t(Mat dest, Mat a);
void scaleRow(Mat m, size_t row, nn_real alpha);

// Thread pool & PRNG controls
void nnSetNumThreads(int n); // 0 = auto (physical cores), >=1 = explicit
int  nnGetNumThreads(void);
void nnSeed(uint64_t seed);

#endif // !NN

#if defined(nn_core) && !defined(NN_IMPLEMENTATION)
#define NN_IMPLEMENTATION

#define NN_MAGIC_V1 "nn.h.mat"
#define NN_MAGIC_V2 "nn.h.m2"
#define NN_MAX_LAYERS 1024
#define NN_MAX_WIDTH (1u << 20)
#define NN_MAX_THREADS 64

#ifdef NN_DOUBLE
  #define NN_PAD(cols) (((cols) + 7u) & ~(size_t)7u)
#else
  #define NN_PAD(cols) (((cols) + 15u) & ~(size_t)15u)
#endif

// ---- Aligned allocation ----

static inline void *nn__alloc64(size_t bytes) {
  if (bytes < 64) bytes = 64;
  bytes = (bytes + 63u) & ~(size_t)63u;
  void *p = NULL;
  int rc = posix_memalign(&p, 64, bytes);
  assert(rc == 0 && p != NULL);
  memset(p, 0, bytes);
  return p;
}

// ---- Timing ----

void getT(double *ss) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  *ss = ts.tv_sec + ts.tv_nsec / 1000000000.0;
}

// ---- Fast PRNG (xoshiro256**) ----

static uint64_t nn__rng_s[4];
static bool nn__rng_seeded = false;

static inline uint64_t nn__splitmix64(uint64_t *x) {
  uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void nnSeed(uint64_t seed) {
  uint64_t z = seed;
  nn__rng_s[0] = nn__splitmix64(&z);
  nn__rng_s[1] = nn__splitmix64(&z);
  nn__rng_s[2] = nn__splitmix64(&z);
  nn__rng_s[3] = nn__splitmix64(&z);
  nn__rng_seeded = true;
}

static inline void nn__rng_ensure(void) {
  if (!nn__rng_seeded) {
    uint64_t s = ((uint64_t)(unsigned)rand() << 32) ^ (uint64_t)(unsigned)rand() ^ 0x9e3779b97f4a7c15ULL;
    nnSeed(s);
  }
}

static inline uint64_t nn__rotl(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

static inline uint64_t nn__rng_next(void) {
  nn__rng_ensure();
  const uint64_t res = nn__rotl(nn__rng_s[1] * 5, 7) * 9;
  const uint64_t t = nn__rng_s[1] << 17;
  nn__rng_s[2] ^= nn__rng_s[0];
  nn__rng_s[3] ^= nn__rng_s[1];
  nn__rng_s[1] ^= nn__rng_s[2];
  nn__rng_s[0] ^= nn__rng_s[3];
  nn__rng_s[2] ^= t;
  nn__rng_s[3] = nn__rotl(nn__rng_s[3], 45);
  return res;
}

static inline nn_real nn__rng_u01(void) {
#ifdef NN_DOUBLE
  return (double)(nn__rng_next() >> 11) * (1.0 / 9007199254740992.0);
#else
  return (float)(nn__rng_next() >> 40) * (1.0f / 16777216.0f);
#endif
}

// ---- Persistent Physical-Core Thread Pool ----

typedef void (*nn__task_fn)(int tid, int nthreads, void *ctx);

static struct {
  pthread_t *threads;
  int n_threads;      // active total threads (1 = main only)
  int requested;      // 0 = auto, >=1 = explicit
  bool started;
  bool atexit_reg;
  nn__task_fn fn;
  void *ctx;
  _Atomic uint64_t gen;
  _Atomic int active;
  _Atomic int sleeping;
  _Atomic bool shutdown;
  pthread_mutex_t mu;
  pthread_cond_t cv;
} nn__pool = {
  .mu = PTHREAD_MUTEX_INITIALIZER,
  .cv = PTHREAD_COND_INITIALIZER,
};

static inline void nn__cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

static int nn__detect_physical_cores(void) {
  const char *env = getenv("NN_NUM_THREADS");
  if (env && env[0]) {
    int v = atoi(env);
    if (v >= 1) return v > NN_MAX_THREADS ? NN_MAX_THREADS : v;
  }

#ifdef __linux__
  int pkgs[256], cores[256], count = 0;
  for (int cpu = 0; cpu < 256; cpu++) {
    char p_path[128], c_path[128];
    snprintf(p_path, sizeof(p_path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    snprintf(c_path, sizeof(c_path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
    FILE *fp = fopen(p_path, "r");
    FILE *fc = fopen(c_path, "r");
    if (!fp || !fc) {
      if (fp) fclose(fp);
      if (fc) fclose(fc);
      continue;
    }
    int pkg = -1, core = -1;
    int ok = (fscanf(fp, "%d", &pkg) == 1) && (fscanf(fc, "%d", &core) == 1);
    fclose(fp);
    fclose(fc);
    if (!ok) continue;
    bool seen = false;
    for (int i = 0; i < count; i++) {
      if (pkgs[i] == pkg && cores[i] == core) { seen = true; break; }
    }
    if (!seen && count < 256) {
      pkgs[count] = pkg;
      cores[count] = core;
      count++;
    }
  }
  if (count >= 1) return count > NN_MAX_THREADS ? NN_MAX_THREADS : count;
#endif

  long onln = sysconf(_SC_NPROCESSORS_ONLN);
  if (onln < 1) onln = 1;
  if (onln > NN_MAX_THREADS) onln = NN_MAX_THREADS;
  return (int)onln;
}

static void *nn__worker_main(void *arg) {
  int tid = (int)(intptr_t)arg;
  uint64_t my_gen = 0;
  for (;;) {
    bool wake = false;
    for (int spin = 0; spin < 2000; spin++) {
      if (atomic_load_explicit(&nn__pool.gen, memory_order_acquire) != my_gen ||
          atomic_load_explicit(&nn__pool.shutdown, memory_order_acquire)) {
        wake = true;
        break;
      }
      nn__cpu_pause();
    }
    if (!wake) {
      pthread_mutex_lock(&nn__pool.mu);
      atomic_fetch_add_explicit(&nn__pool.sleeping, 1, memory_order_seq_cst);
      while (atomic_load_explicit(&nn__pool.gen, memory_order_seq_cst) == my_gen &&
             !atomic_load_explicit(&nn__pool.shutdown, memory_order_seq_cst)) {
        pthread_cond_wait(&nn__pool.cv, &nn__pool.mu);
      }
      atomic_fetch_sub_explicit(&nn__pool.sleeping, 1, memory_order_relaxed);
      pthread_mutex_unlock(&nn__pool.mu);
    }
    if (atomic_load_explicit(&nn__pool.shutdown, memory_order_acquire)) break;
    uint64_t g = atomic_load_explicit(&nn__pool.gen, memory_order_acquire);
    if (g != my_gen) {
      my_gen = g;
      nn__task_fn fn = nn__pool.fn;
      void *ctx = nn__pool.ctx;
      fn(tid, nn__pool.n_threads, ctx);
      atomic_fetch_sub_explicit(&nn__pool.active, 1, memory_order_release);
    }
  }
  return NULL;
}

static void nn__pool_shutdown(void) {
  if (!nn__pool.started) return;
  if (nn__pool.n_threads > 1 && nn__pool.threads) {
    pthread_mutex_lock(&nn__pool.mu);
    atomic_store_explicit(&nn__pool.shutdown, true, memory_order_seq_cst);
    pthread_cond_broadcast(&nn__pool.cv);
    pthread_mutex_unlock(&nn__pool.mu);
    for (int i = 0; i < nn__pool.n_threads - 1; i++) {
      pthread_join(nn__pool.threads[i], NULL);
    }
    free(nn__pool.threads);
    nn__pool.threads = NULL;
  }
  atomic_store_explicit(&nn__pool.shutdown, false, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.gen, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.active, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.sleeping, 0, memory_order_relaxed);
  nn__pool.started = false;
}

static void nn__pool_ensure(void) {
  if (nn__pool.started) return;
  openblas_set_num_threads(1);
  int target = nn__pool.requested > 0 ? nn__pool.requested : nn__detect_physical_cores();
  if (target < 1) target = 1;
  if (target > NN_MAX_THREADS) target = NN_MAX_THREADS;
  nn__pool.n_threads = target;
  atomic_store_explicit(&nn__pool.shutdown, false, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.gen, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.active, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.sleeping, 0, memory_order_relaxed);
  if (target > 1) {
    nn__pool.threads = malloc((size_t)(target - 1) * sizeof(pthread_t));
    assert(nn__pool.threads != NULL);
    for (int i = 1; i < target; i++) {
      int rc = pthread_create(&nn__pool.threads[i - 1], NULL, nn__worker_main, (void *)(intptr_t)i);
      assert(rc == 0);
    }
  }
  nn__pool.started = true;
  if (!nn__pool.atexit_reg) {
    atexit(nn__pool_shutdown);
    nn__pool.atexit_reg = true;
  }
}

void nnSetNumThreads(int n) {
  if (n < 0) n = 0;
  if (n > NN_MAX_THREADS) n = NN_MAX_THREADS;
  int resolved = n > 0 ? n : nn__detect_physical_cores();
  if (nn__pool.started && nn__pool.n_threads == resolved) {
    nn__pool.requested = n;
    return;
  }
  if (nn__pool.started) nn__pool_shutdown();
  nn__pool.requested = n;
  nn__pool_ensure();
}

int nnGetNumThreads(void) {
  nn__pool_ensure();
  return nn__pool.n_threads;
}

static inline void nn__pool_run(nn__task_fn fn, void *ctx) {
  nn__pool_ensure();
  int nt = nn__pool.n_threads;
  if (nt <= 1) {
    fn(0, 1, ctx);
    return;
  }
  nn__pool.fn = fn;
  nn__pool.ctx = ctx;
  atomic_store_explicit(&nn__pool.active, nt - 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&nn__pool.gen, 1, memory_order_seq_cst);
  if (atomic_load_explicit(&nn__pool.sleeping, memory_order_seq_cst) > 0) {
    pthread_mutex_lock(&nn__pool.mu);
    pthread_cond_broadcast(&nn__pool.cv);
    pthread_mutex_unlock(&nn__pool.mu);
  }
  fn(0, nt, ctx);
  while (atomic_load_explicit(&nn__pool.active, memory_order_acquire) != 0) {
    nn__cpu_pause();
  }
}

// ---- AVX2 + FMA Vectorized & Fused Kernels ----

#if defined(__AVX2__) && defined(__FMA__) && !defined(NN_DOUBLE)
#define NN_USE_AVX2_F32 1

static inline __m256 nn__exp256_ps(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.3f);
  const __m256 hi = _mm256_set1_ps(88.0f);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);

  const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);

  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

  // Degree-6 Horner polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
  __m256 p = _mm256_set1_ps(1.0f / 720.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

  __m256i ni = _mm256_cvtps_epi32(fx);
  ni = _mm256_max_epi32(_mm256_min_epi32(ni, _mm256_set1_epi32(127)), _mm256_set1_epi32(-126));
  __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
  return _mm256_mul_ps(p, pow2n);
}

static inline __m256 nn__sigmoid256_ps(__m256 z) {
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 t = _mm256_sub_ps(_mm256_setzero_ps(), z);
  return _mm256_div_ps(one, _mm256_add_ps(one, nn__exp256_ps(t)));
}

static inline float nn__hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 sums = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

static inline float nn__hmax256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_max_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 mx = _mm_max_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, mx);
  mx = _mm_max_ss(mx, shuf);
  return _mm_cvtss_f32(mx);
}
#endif

nn_real sig(nn_real a) {
  if (a < NN_REAL_C(-87.3)) return NN_REAL_C(0.0);
  return NN_REAL_C(1.0) / (NN_REAL_C(1.0) + NN_EXP(-a));
}

static inline void nn__sig_vec(nn_real *x, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  for (; j + 8 <= n; j += 8) {
    __m256 v = _mm256_loadu_ps(x + j);
    _mm256_storeu_ps(x + j, nn__sigmoid256_ps(v));
  }
#endif
  for (; j < n; j++) x[j] = sig(x[j]);
}

void matSig(Mat m) {
  if (m.stride == m.cols) {
    nn__sig_vec(m.s, m.rows * m.cols);
    return;
  }
  for (size_t i = 0; i < m.rows; i++) {
    nn__sig_vec(&mat_at(m, i, 0), m.cols);
  }
}

static inline void nn__bias_act_inplace(nn_real *Z, size_t rows, size_t cols, size_t ldz,
                                        const nn_real *bias, nnAct act) {
#ifdef NN_USE_AVX2_F32
  const __m256 zero = _mm256_setzero_ps();
  if (act == NN_ACT_RELU) {
    for (size_t i = 0; i < rows; i++) {
      nn_real *r = Z + i * ldz;
      size_t j = 0;
      for (; j + 16 <= cols; j += 16) {
        __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
        __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(r + j + 8), _mm256_loadu_ps(bias + j + 8));
        _mm256_storeu_ps(r + j, _mm256_max_ps(v0, zero));
        _mm256_storeu_ps(r + j + 8, _mm256_max_ps(v1, zero));
      }
      for (; j + 8 <= cols; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(r + j, _mm256_max_ps(v, zero));
      }
      for (; j < cols; j++) {
        nn_real z = r[j] + bias[j];
        r[j] = z > 0.0f ? z : 0.0f;
      }
    }
  } else {
    for (size_t i = 0; i < rows; i++) {
      nn_real *r = Z + i * ldz;
      size_t j = 0;
      for (; j + 8 <= cols; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(r + j, nn__sigmoid256_ps(v));
      }
      for (; j < cols; j++) r[j] = sig(r[j] + bias[j]);
    }
  }
#else
  for (size_t i = 0; i < rows; i++) {
    nn_real *r = Z + i * ldz;
    if (act == NN_ACT_RELU) {
      for (size_t j = 0; j < cols; j++) {
        nn_real z = r[j] + bias[j];
        r[j] = z > NN_REAL_C(0.0) ? z : NN_REAL_C(0.0);
      }
    } else {
      for (size_t j = 0; j < cols; j++) r[j] = sig(r[j] + bias[j]);
    }
  }
#endif
}

static inline void nn__bias_softmax_inplace(nn_real *Z, size_t rows, size_t cols, size_t ldz,
                                            const nn_real *bias) {
  for (size_t i = 0; i < rows; i++) {
    nn_real *r = Z + i * ldz;
    nn_real mx = -1e30f;
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (; j + 8 <= cols; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(r + j, v);
        vmax = _mm256_max_ps(vmax, v);
      }
      mx = nn__hmax256_ps(vmax);
    }
#endif
    for (; j < cols; j++) {
      nn_real v = r[j] + bias[j];
      r[j] = v;
      if (v > mx) mx = v;
    }

    double sum = 0.0;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vsum = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 e = nn__exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(r + j), vmx));
        _mm256_storeu_ps(r + j, e);
        vsum = _mm256_add_ps(vsum, e);
      }
      sum = (double)nn__hsum256_ps(vsum);
    }
#endif
    for (; j < cols; j++) {
      nn_real e = NN_EXP(r[j] - mx);
      r[j] = e;
      sum += (double)e;
    }

    nn_real inv_s = (nn_real)(1.0 / sum);
    j = 0;
#ifdef NN_USE_AVX2_F32
    __m256 vinv = _mm256_set1_ps(inv_s);
    for (; j + 8 <= cols; j += 8) {
      _mm256_storeu_ps(r + j, _mm256_mul_ps(_mm256_loadu_ps(r + j), vinv));
    }
#endif
    for (; j < cols; j++) r[j] *= inv_s;
  }
}

static inline double nn__mse_bwd(const nn_real *A, size_t lda,
                                 const nn_real *Y, size_t ldy,
                                 nn_real *D, size_t ldd,
                                 nn_real *dB, size_t rows, size_t cols, nnAct act) {
  double cost = 0.0;
#ifdef NN_USE_AVX2_F32
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  for (size_t i = 0; i < rows; i++) {
    const nn_real *a = A + i * lda;
    const nn_real *y = Y + i * ldy;
    nn_real *d = D + i * ldd;
    __m256 vcost = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 8 <= cols; j += 8) {
      __m256 va = _mm256_loadu_ps(a + j);
      __m256 vy = _mm256_loadu_ps(y + j);
      __m256 vd = _mm256_sub_ps(va, vy);
      vcost = _mm256_fmadd_ps(vd, vd, vcost);
      __m256 vdz;
      if (act == NN_ACT_RELU) {
        __m256 mask = _mm256_cmp_ps(va, zero, _CMP_GT_OQ);
        vdz = _mm256_and_ps(_mm256_mul_ps(two, vd), mask);
      } else {
        vdz = _mm256_mul_ps(_mm256_mul_ps(two, vd), _mm256_mul_ps(va, _mm256_sub_ps(one, va)));
      }
      _mm256_storeu_ps(d + j, vdz);
      _mm256_storeu_ps(dB + j, _mm256_add_ps(_mm256_loadu_ps(dB + j), vdz));
    }
    cost += (double)nn__hsum256_ps(vcost);
    for (; j < cols; j++) {
      nn_real av = a[j];
      nn_real diff = av - y[j];
      cost += (double)diff * (double)diff;
      nn_real dz = (act == NN_ACT_RELU)
        ? (av > 0.0f ? 2.0f * diff : 0.0f)
        : (2.0f * diff * av * (1.0f - av));
      d[j] = dz;
      dB[j] += dz;
    }
  }
#else
  for (size_t i = 0; i < rows; i++) {
    const nn_real *a = A + i * lda;
    const nn_real *y = Y + i * ldy;
    nn_real *d = D + i * ldd;
    for (size_t j = 0; j < cols; j++) {
      nn_real av = a[j];
      nn_real diff = av - y[j];
      cost += (double)diff * (double)diff;
      nn_real dz = (act == NN_ACT_RELU)
        ? (av > NN_REAL_C(0.0) ? NN_REAL_C(2.0) * diff : NN_REAL_C(0.0))
        : (NN_REAL_C(2.0) * diff * av * (NN_REAL_C(1.0) - av));
      d[j] = dz;
      dB[j] += dz;
    }
  }
#endif
  return cost;
}

static inline double nn__softmax_ce_bwd(const nn_real *Z, size_t ldz,
                                        const nn_real *bias,
                                        const nn_real *Y, size_t ldy,
                                        nn_real *D, size_t ldd,
                                        nn_real *dB, size_t rows, size_t cols) {
  double cost = 0.0;
  for (size_t i = 0; i < rows; i++) {
    const nn_real *z = Z + i * ldz;
    const nn_real *y = Y + i * ldy;
    nn_real *d = D + i * ldd;

    nn_real mx = -1e30f;
    double sum_y = 0.0;
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      __m256 vsy = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 vz = _mm256_add_ps(_mm256_loadu_ps(z + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(d + j, vz);
        vmax = _mm256_max_ps(vmax, vz);
        vsy = _mm256_add_ps(vsy, _mm256_loadu_ps(y + j));
      }
      mx = nn__hmax256_ps(vmax);
      sum_y = (double)nn__hsum256_ps(vsy);
    }
#endif
    for (; j < cols; j++) {
      nn_real vz = z[j] + bias[j];
      d[j] = vz;
      if (vz > mx) mx = vz;
      sum_y += (double)y[j];
    }

    double sum_e = 0.0;
    double dot_yz = 0.0;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vse = _mm256_setzero_ps();
      __m256 vdyz = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 vsh = _mm256_sub_ps(_mm256_loadu_ps(d + j), vmx);
        __m256 ve = nn__exp256_ps(vsh);
        _mm256_storeu_ps(d + j, ve);
        vse = _mm256_add_ps(vse, ve);
        vdyz = _mm256_fmadd_ps(_mm256_loadu_ps(y + j), vsh, vdyz);
      }
      sum_e = (double)nn__hsum256_ps(vse);
      dot_yz = (double)nn__hsum256_ps(vdyz);
    }
#endif
    for (; j < cols; j++) {
      nn_real sh = d[j] - mx;
      nn_real e = NN_EXP(sh);
      d[j] = e;
      sum_e += (double)e;
      dot_yz += (double)y[j] * (double)sh;
    }

    double log_se = log(sum_e);
    cost += sum_y * log_se - dot_yz;

    nn_real scale = (nn_real)(sum_y / sum_e);
    j = 0;
#ifdef NN_USE_AVX2_F32
    __m256 vscale = _mm256_set1_ps(scale);
    for (; j + 8 <= cols; j += 8) {
      __m256 vdz = _mm256_fmsub_ps(_mm256_loadu_ps(d + j), vscale, _mm256_loadu_ps(y + j));
      _mm256_storeu_ps(d + j, vdz);
      _mm256_storeu_ps(dB + j, _mm256_add_ps(_mm256_loadu_ps(dB + j), vdz));
    }
#endif
    for (; j < cols; j++) {
      nn_real dz = d[j] * scale - y[j];
      d[j] = dz;
      dB[j] += dz;
    }
  }
  return cost;
}

static inline double nn__ce_loss_only(const nn_real *Z, size_t ldz,
                                      const nn_real *bias,
                                      const nn_real *Y, size_t ldy,
                                      size_t rows, size_t cols) {
  double cost = 0.0;
  for (size_t i = 0; i < rows; i++) {
    const nn_real *z = Z + i * ldz;
    const nn_real *y = Y + i * ldy;
    nn_real mx = -1e30f;
    for (size_t j = 0; j < cols; j++) {
      nn_real vz = z[j] + bias[j];
      if (vz > mx) mx = vz;
    }
    double sum_e = 0.0, sum_y = 0.0, dot_yz = 0.0;
    for (size_t j = 0; j < cols; j++) {
      nn_real sh = (z[j] + bias[j]) - mx;
      sum_e += (double)NN_EXP(sh);
      double yv = (double)y[j];
      sum_y += yv;
      dot_yz += yv * (double)sh;
    }
    cost += sum_y * log(sum_e) - dot_yz;
  }
  return cost;
}

static inline void nn__dact_and_db(nn_real *D, size_t ldd,
                                   const nn_real *A, size_t lda,
                                   nn_real *dB, size_t rows, size_t cols, nnAct act) {
#ifdef NN_USE_AVX2_F32
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  if (act == NN_ACT_RELU) {
    for (size_t i = 0; i < rows; i++) {
      nn_real *d = D + i * ldd;
      const nn_real *a = A + i * lda;
      size_t j = 0;
      for (; j + 8 <= cols; j += 8) {
        __m256 mask = _mm256_cmp_ps(_mm256_loadu_ps(a + j), zero, _CMP_GT_OQ);
        __m256 vdz = _mm256_and_ps(_mm256_loadu_ps(d + j), mask);
        _mm256_storeu_ps(d + j, vdz);
        _mm256_storeu_ps(dB + j, _mm256_add_ps(_mm256_loadu_ps(dB + j), vdz));
      }
      for (; j < cols; j++) {
        nn_real dz = a[j] > 0.0f ? d[j] : 0.0f;
        d[j] = dz;
        dB[j] += dz;
      }
    }
  } else {
    for (size_t i = 0; i < rows; i++) {
      nn_real *d = D + i * ldd;
      const nn_real *a = A + i * lda;
      size_t j = 0;
      for (; j + 8 <= cols; j += 8) {
        __m256 va = _mm256_loadu_ps(a + j);
        __m256 vdz = _mm256_mul_ps(_mm256_loadu_ps(d + j), _mm256_mul_ps(va, _mm256_sub_ps(one, va)));
        _mm256_storeu_ps(d + j, vdz);
        _mm256_storeu_ps(dB + j, _mm256_add_ps(_mm256_loadu_ps(dB + j), vdz));
      }
      for (; j < cols; j++) {
        nn_real av = a[j];
        nn_real dz = d[j] * av * (1.0f - av);
        d[j] = dz;
        dB[j] += dz;
      }
    }
  }
#else
  for (size_t i = 0; i < rows; i++) {
    nn_real *d = D + i * ldd;
    const nn_real *a = A + i * lda;
    if (act == NN_ACT_RELU) {
      for (size_t j = 0; j < cols; j++) {
        nn_real dz = a[j] > NN_REAL_C(0.0) ? d[j] : NN_REAL_C(0.0);
        d[j] = dz;
        dB[j] += dz;
      }
    } else {
      for (size_t j = 0; j < cols; j++) {
        nn_real av = a[j];
        nn_real dz = d[j] * av * (NN_REAL_C(1.0) - av);
        d[j] = dz;
        dB[j] += dz;
      }
    }
  }
#endif
}

// ---- Matrix Helpers ----

void printMat(Mat m) {
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) {
      printf("%f, ", (double)mat_at(m, i, j));
    }
    printf("\n");
  }
}

void matRand(Mat a, nn_real min, nn_real max) {
  nn_real span = max - min;
  for (size_t i = 0; i < a.rows; i++) {
    for (size_t j = 0; j < a.cols; j++) {
      mat_at(a, i, j) = min + nn__rng_u01() * span;
    }
  }
}

Mat matAlloc(size_t rows, size_t cols) {
  assert(rows > 0);
  assert(cols > 0);
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.s = nn__alloc64(rows * cols * sizeof(nn_real));
  return m;
}

void matFree(Mat m) {
  free(m.s);
}

void matSum(Mat dest, Mat a) {
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (size_t i = 0; i < a.rows; i++) {
    for (size_t j = 0; j < a.cols; j++) {
      mat_at(dest, i, j) += mat_at(a, i, j);
    }
  }
}

void matSum_t(Mat dest, Mat a) {
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (size_t i = 0; i < a.rows; i++) {
    NN_CBLAS_AXPY((int)a.cols, NN_REAL_C(1.0), &mat_at(a, i, 0), 1, &mat_at(dest, i, 0), 1);
  }
}

void matProd(Mat dest, Mat a, Mat b) {
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  for (size_t i = 0; i < dest.rows; i++) {
    for (size_t j = 0; j < dest.cols; j++) {
      nn_real acc = NN_REAL_C(0.0);
      for (size_t k = 0; k < a.cols; k++) {
        acc += mat_at(a, i, k) * mat_at(b, k, j);
      }
      mat_at(dest, i, j) = acc;
    }
  }
}

void matProd_t(Mat dest, Mat a, Mat b) {
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)a.rows, (int)b.cols, (int)a.cols,
                NN_REAL_C(1.0), a.s, (int)a.stride,
                b.s, (int)b.stride, NN_REAL_C(0.0), dest.s, (int)dest.stride);
}

void scaleRow(Mat m, size_t row, nn_real alpha) {
  assert(row < m.rows);
  NN_CBLAS_SCAL((int)m.cols, alpha, &mat_at(m, row, 0), 1);
}

void matFill(Mat m, nn_real x) {
  if (x == NN_REAL_C(0.0) && m.stride == m.cols) {
    memset(m.s, 0, m.rows * m.cols * sizeof(nn_real));
    return;
  }
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) {
      mat_at(m, i, j) = x;
    }
  }
}

void matCopy(Mat dst, Mat src) {
  assert(src.cols == dst.cols);
  assert(src.rows == dst.rows);
  if (src.stride == src.cols && dst.stride == dst.cols) {
    memcpy(dst.s, src.s, dst.rows * dst.cols * sizeof(nn_real));
    return;
  }
  for (size_t i = 0; i < src.rows; i++) {
    memcpy(&mat_at(dst, i, 0), &mat_at(src, i, 0), src.cols * sizeof(nn_real));
  }
}

Mat matRow(Mat m, size_t i) {
  assert(i < m.rows);
  return (Mat){.rows = 1,
               .cols = m.cols,
               .stride = m.stride,
               .s = &mat_at(m, i, 0)};
}

Mat matSlice(Mat m, size_t n, size_t i) {
  assert(n > 0);
  assert(i + n <= m.rows);
  return (Mat){.rows = n,
               .cols = m.cols,
               .stride = m.stride,
               .s = m.s + (i * m.stride)};
}

void shuffleRows(Mat m) {
  if (m.rows < 2) return;
  nn_real *temp = malloc(sizeof(nn_real) * m.cols);
  assert(temp != NULL);
  size_t row_bytes = m.cols * sizeof(nn_real);
  for (size_t i = m.rows - 1; i > 0; i--) {
    size_t j = (size_t)(nn__rng_next() % (i + 1));
    if (i == j) continue;
    memcpy(temp, &mat_at(m, i, 0), row_bytes);
    memcpy(&mat_at(m, i, 0), &mat_at(m, j, 0), row_bytes);
    memcpy(&mat_at(m, j, 0), temp, row_bytes);
  }
  free(temp);
}

Mat combineCols(Mat a, Mat b) {
  assert(a.rows == b.rows);
  Mat c = matAlloc(a.rows, a.cols + b.cols);
  for (size_t i = 0; i < a.rows; i++) {
    memcpy(&mat_at(c, i, 0), &mat_at(a, i, 0), sizeof(nn_real) * a.cols);
    memcpy(&mat_at(c, i, a.cols), &mat_at(b, i, 0), sizeof(nn_real) * b.cols);
  }
  return c;
}

size_t matArgmax(Mat row) {
  assert(row.rows == 1);
  assert(row.cols > 0);
  size_t best = 0;
  nn_real bestv = mat_at(row, 0, 0);
  for (size_t j = 1; j < row.cols; j++) {
    nn_real v = mat_at(row, 0, j);
    if (v > bestv) { bestv = v; best = j; }
  }
  return best;
}

// ---- Persistent Workspace ----

struct nn__Workspace {
  size_t n_layers;
  size_t max_w;
  size_t total_p;
  size_t p_pad;
  size_t *w_off;      // offset of layer l weights in flat grad buffer
  size_t *b_off;      // offset of layer l biases in flat grad buffer

  // Regime 1 (data-parallel) per-thread scratch
  int dp_nt;
  size_t dp_tile;
  nn_real *dp_buf;
  size_t dp_thread_stride;
  nn_real *dp_grad;
  double *dp_cost;

  // Regime 2 (slab-parallel) shared activation/delta scratch
  size_t sp_cap;
  int sp_nt;
  nn_real *sp_buf;
  nn_real *sp_db;

  // Forward batch scratch
  size_t fb_cap;
  nn_real *fb_buf;

  // Stochastic index permutation & contiguous mini-batch gather buffers
  uint32_t *perm;
  size_t perm_n;
  const nn_real *perm_src;
  size_t batch_cap;
  nn_real *batch_in;
  nn_real *batch_out;
};

static void nn__ws_free(struct nn__Workspace *ws) {
  if (!ws) return;
  free(ws->w_off);
  free(ws->b_off);
  free(ws->dp_buf);
  free(ws->dp_grad);
  free(ws->dp_cost);
  free(ws->sp_buf);
  free(ws->sp_db);
  free(ws->fb_buf);
  free(ws->perm);
  free(ws->batch_in);
  free(ws->batch_out);
  free(ws);
}

static struct nn__Workspace *nn__ws_alloc(nNet nn) {
  struct nn__Workspace *ws = calloc(1, sizeof(*ws));
  assert(ws != NULL);
  ws->n_layers = nn.l;
  ws->w_off = malloc(nn.l * sizeof(size_t));
  ws->b_off = malloc(nn.l * sizeof(size_t));
  assert(ws->w_off && ws->b_off);
  size_t maxw = nn.acts[0].cols;
  size_t p = 0;
  for (size_t l = 0; l < nn.l; l++) {
    ws->w_off[l] = p;
    p += nn.weights[l].rows * nn.weights[l].cols;
    ws->b_off[l] = p;
    p += nn.biases[l].cols;
    if (nn.acts[l + 1].cols > maxw) maxw = nn.acts[l + 1].cols;
  }
  ws->max_w = maxw;
  ws->total_p = p;
  ws->p_pad = NN_PAD(p);
  return ws;
}

static void nn__ws_ensure_dp(struct nn__Workspace *ws, nNet nn, int nt, size_t tile) {
  if (ws->dp_nt >= nt && ws->dp_tile >= tile && ws->dp_buf && ws->dp_grad && ws->dp_cost) return;
  free(ws->dp_buf);
  free(ws->dp_grad);
  free(ws->dp_cost);

  size_t act_elems = 0;
  for (size_t l = 1; l <= nn.l; l++) act_elems += tile * NN_PAD(nn.acts[l].cols);
  size_t delta_elems = 2 * tile * NN_PAD(ws->max_w);
  ws->dp_thread_stride = NN_PAD(act_elems + delta_elems);

  ws->dp_buf = nn__alloc64((size_t)nt * ws->dp_thread_stride * sizeof(nn_real));
  ws->dp_grad = nn__alloc64((size_t)nt * ws->p_pad * sizeof(nn_real));
  ws->dp_cost = nn__alloc64((size_t)nt * sizeof(double));
  ws->dp_nt = nt;
  ws->dp_tile = tile;
}

static void nn__ws_ensure_sp(struct nn__Workspace *ws, nNet nn, size_t rows, int nt) {
  if (ws->sp_cap >= rows && ws->sp_nt >= nt && ws->sp_buf && ws->sp_db) return;
  size_t cap = ws->sp_cap >= rows ? ws->sp_cap : rows;
  int n = ws->sp_nt >= nt ? ws->sp_nt : nt;
  free(ws->sp_buf);
  free(ws->sp_db);
  size_t elems = 0;
  for (size_t l = 1; l <= nn.l; l++) elems += cap * NN_PAD(nn.acts[l].cols);
  elems += 2 * cap * NN_PAD(ws->max_w);
  ws->sp_buf = nn__alloc64(elems * sizeof(nn_real));
  ws->sp_db = nn__alloc64((size_t)n * NN_PAD(ws->max_w) * sizeof(nn_real));
  ws->sp_cap = cap;
  ws->sp_nt = n;
}

static void nn__ws_ensure_fb(struct nn__Workspace *ws, size_t rows) {
  if (ws->fb_cap >= rows && ws->fb_buf) return;
  free(ws->fb_buf);
  ws->fb_buf = nn__alloc64(2 * rows * NN_PAD(ws->max_w) * sizeof(nn_real));
  ws->fb_cap = rows;
}

// ---- Network Lifecycle ----

nNet nnAllocEx(size_t *layers, size_t l, nnAct act, nnLoss loss) {
  assert(l >= 2);
  nNet r_nn;
  r_nn.l = l - 1;
  r_nn.act = act;
  r_nn.loss = loss;
  r_nn.weights = malloc(sizeof(*r_nn.weights) * r_nn.l);
  r_nn.biases = malloc(sizeof(*r_nn.biases) * r_nn.l);
  r_nn.acts = malloc(sizeof(*r_nn.acts) * (r_nn.l + 1));
  assert(r_nn.weights && r_nn.biases && r_nn.acts);

  r_nn.acts[0] = matAlloc(1, layers[0]);
  for (size_t i = 1; i < l; i++) {
    r_nn.weights[i - 1] = matAlloc(r_nn.acts[i - 1].cols, layers[i]);
    r_nn.biases[i - 1] = matAlloc(1, layers[i]);
    r_nn.acts[i] = matAlloc(1, layers[i]);
  }
  r_nn.ws = nn__ws_alloc(r_nn);
  return r_nn;
}

nNet nnAlloc(size_t *layers, size_t l) {
  return nnAllocEx(layers, l, NN_ACT_SIGMOID, NN_LOSS_MSE);
}

void nnFree(nNet nn) {
  nn__ws_free(nn.ws);
  for (size_t i = 0; i < nn.l; i++) {
    matFree(nn.weights[i]);
    matFree(nn.biases[i]);
  }
  for (size_t i = 0; i <= nn.l; i++) {
    matFree(nn.acts[i]);
  }
  free(nn.weights);
  free(nn.biases);
  free(nn.acts);
}

// He/Kaiming uniform for ReLU hidden layers; Glorot/Xavier uniform for Sigmoid/output layers.
void nnRand(nNet n) {
  for (size_t i = 0; i < n.l; i++) {
    bool is_relu_hidden = (n.act == NN_ACT_RELU) && (i + 1 < n.l || n.loss == NN_LOSS_MSE);
    nn_real lim;
    if (is_relu_hidden) {
      lim = NN_SQRT(NN_REAL_C(6.0) / (nn_real)n.weights[i].rows);
    } else {
      lim = NN_SQRT(NN_REAL_C(6.0) / (nn_real)(n.weights[i].rows + n.weights[i].cols));
    }
    matRand(n.weights[i], -lim, lim);
    matFill(n.biases[i], NN_REAL_C(0.0));
  }
}

void nnPrint(nNet n) {
  for (size_t i = 0; i < n.l; i++) {
    printf("weights %zu \n", i);
    printMat(n.weights[i]);
    printf("biases %zu \n", i);
    printMat(n.biases[i]);
  }
}

void nnNull(nNet nn) {
  for (size_t i = 0; i < nn.l; i++) {
    matFill(nn.weights[i], NN_REAL_C(0.0));
    matFill(nn.biases[i], NN_REAL_C(0.0));
    matFill(nn.acts[i], NN_REAL_C(0.0));
  }
  matFill(nn.acts[nn.l], NN_REAL_C(0.0));
}

// ---- Forward & Cost ----

void nnForward(nNet n) {
  for (size_t i = 0; i < n.l; i++) {
    Mat ap = n.acts[i];
    Mat w = n.weights[i];
    Mat an = n.acts[i + 1];
    NN_CBLAS_GEMV(CblasRowMajor, CblasTrans, (int)w.rows, (int)w.cols,
                  NN_REAL_C(1.0), w.s, (int)w.stride,
                  ap.s, 1, NN_REAL_C(0.0), an.s, 1);
    if (i + 1 == n.l && n.loss == NN_LOSS_SOFTMAX_CE) {
      nn__bias_softmax_inplace(an.s, 1, an.cols, an.stride, n.biases[i].s);
    } else {
      nn__bias_act_inplace(an.s, 1, an.cols, an.stride, n.biases[i].s, n.act);
    }
  }
}

struct nn__FbCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t off;
  size_t chunk;
  nn_real *buf0;
  nn_real *buf1;
  size_t ld;
};

static void nn__fb_worker(int tid, int nt, void *vctx) {
  struct nn__FbCtx *c = (struct nn__FbCtx *)vctx;
  size_t b0 = (c->chunk * (size_t)tid) / (size_t)nt;
  size_t b1 = (c->chunk * (size_t)(tid + 1)) / (size_t)nt;
  if (b0 >= b1) return;
  size_t m = b1 - b0;
  size_t L = c->nn.l;

  const nn_real *cur = &mat_at(c->in, c->off + b0, 0);
  size_t ldc = c->in.stride;
  nn_real *dst0 = c->buf0 + b0 * c->ld;
  nn_real *dst1 = c->buf1 + b0 * c->ld;

  for (size_t l = 0; l < L; l++) {
    Mat w = c->nn.weights[l];
    bool is_last = (l + 1 == L);
    nn_real *out_p = is_last ? &mat_at(c->out, c->off + b0, 0) : ((l & 1) ? dst1 : dst0);
    size_t ldo = is_last ? c->out.stride : c->ld;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  (int)m, (int)w.cols, (int)w.rows,
                  NN_REAL_C(1.0), cur, (int)ldc,
                  w.s, (int)w.stride,
                  NN_REAL_C(0.0), out_p, (int)ldo);
    if (is_last && c->nn.loss == NN_LOSS_SOFTMAX_CE) {
      nn__bias_softmax_inplace(out_p, m, w.cols, ldo, c->nn.biases[l].s);
    } else {
      nn__bias_act_inplace(out_p, m, w.cols, ldo, c->nn.biases[l].s, c->nn.act);
    }
    cur = out_p;
    ldc = ldo;
  }
}

void nnForwardBatch(nNet nn, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(in.cols == nnInput(nn).cols);
  assert(out.cols == nnOutput(nn).cols);
  nn__pool_ensure();
  size_t n = in.rows;
  size_t max_chunk = 512;
  if (n < max_chunk) max_chunk = n;
  nn__ws_ensure_fb(nn.ws, max_chunk);
  size_t ld = NN_PAD(nn.ws->max_w);
  nn_real *buf0 = nn.ws->fb_buf;
  nn_real *buf1 = buf0 + max_chunk * ld;

  for (size_t off = 0; off < n; off += max_chunk) {
    size_t m = n - off < max_chunk ? n - off : max_chunk;
    struct nn__FbCtx ctx = {nn, in, out, off, m, buf0, buf1, ld};
    if (m >= (size_t)nn__pool.n_threads * 4 && nn__pool.n_threads > 1) {
      nn__pool_run(nn__fb_worker, &ctx);
    } else {
      nn__fb_worker(0, 1, &ctx);
    }
  }
}

struct nn__CostCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t off;
  size_t chunk;
  nn_real *buf0;
  nn_real *buf1;
  size_t ld;
  double partial[NN_MAX_THREADS];
};

static void nn__cost_worker(int tid, int nt, void *vctx) {
  struct nn__CostCtx *c = (struct nn__CostCtx *)vctx;
  size_t b0 = (c->chunk * (size_t)tid) / (size_t)nt;
  size_t b1 = (c->chunk * (size_t)(tid + 1)) / (size_t)nt;
  if (b0 >= b1) { c->partial[tid] = 0.0; return; }
  size_t m = b1 - b0;
  size_t L = c->nn.l;

  const nn_real *cur = &mat_at(c->in, c->off + b0, 0);
  size_t ldc = c->in.stride;
  nn_real *dst0 = c->buf0 + b0 * c->ld;
  nn_real *dst1 = c->buf1 + b0 * c->ld;

  for (size_t l = 0; l < L; l++) {
    Mat w = c->nn.weights[l];
    bool is_last = (l + 1 == L);
    nn_real *out_p = (l & 1) ? dst1 : dst0;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  (int)m, (int)w.cols, (int)w.rows,
                  NN_REAL_C(1.0), cur, (int)ldc,
                  w.s, (int)w.stride,
                  NN_REAL_C(0.0), out_p, (int)c->ld);
    if (is_last && c->nn.loss == NN_LOSS_SOFTMAX_CE) {
      c->partial[tid] = nn__ce_loss_only(out_p, c->ld, c->nn.biases[l].s,
                                         &mat_at(c->out, c->off + b0, 0), c->out.stride, m, w.cols);
      return;
    }
    nn__bias_act_inplace(out_p, m, w.cols, c->ld, c->nn.biases[l].s, c->nn.act);
    cur = out_p;
    ldc = c->ld;
  }

  double acc = 0.0;
  size_t oc = c->out.cols;
  for (size_t i = 0; i < m; i++) {
    const nn_real *a = cur + i * c->ld;
    const nn_real *y = &mat_at(c->out, c->off + b0 + i, 0);
    for (size_t j = 0; j < oc; j++) {
      double d = (double)a[j] - (double)y[j];
      acc += d * d;
    }
  }
  c->partial[tid] = acc;
}

double nnCost(nNet n, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(in.cols == nnInput(n).cols);
  assert(out.cols == nnOutput(n).cols);
  nn__pool_ensure();
  size_t total = in.rows;
  size_t max_chunk = 512;
  if (total < max_chunk) max_chunk = total;
  nn__ws_ensure_fb(n.ws, max_chunk);
  size_t ld = NN_PAD(n.ws->max_w);
  nn_real *buf0 = n.ws->fb_buf;
  nn_real *buf1 = buf0 + max_chunk * ld;

  double cost = 0.0;
  for (size_t off = 0; off < total; off += max_chunk) {
    size_t m = total - off < max_chunk ? total - off : max_chunk;
    struct nn__CostCtx ctx = {n, in, out, off, m, buf0, buf1, ld, {0}};
    int nt = (m >= (size_t)nn__pool.n_threads * 4 && nn__pool.n_threads > 1) ? nn__pool.n_threads : 1;
    if (nt > 1) nn__pool_run(nn__cost_worker, &ctx);
    else nn__cost_worker(0, 1, &ctx);
    for (int t = 0; t < nt; t++) cost += ctx.partial[t];
  }
  return cost / (double)total;
}

// ---- Two-Regime Batched Backprop ----

// Regime 1: Data-parallel cache-tiled
struct nn__DpCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t tile;
};

static void nn__dp_worker(int tid, int nt, void *vctx) {
  struct nn__DpCtx *c = (struct nn__DpCtx *)vctx;
  nNet nn = c->nn;
  struct nn__Workspace *ws = nn.ws;
  size_t B = c->in.rows;
  size_t L = nn.l;
  size_t b0 = (B * (size_t)tid) / (size_t)nt;
  size_t b1 = (B * (size_t)(tid + 1)) / (size_t)nt;

  nn_real *gbuf = ws->dp_grad + (size_t)tid * ws->p_pad;
  double cost = 0.0;
  if (b0 >= b1) {
    memset(gbuf, 0, ws->total_p * sizeof(nn_real));
    ws->dp_cost[tid] = 0.0;
    return;
  }

  // Zero only biases up front; weights are overwritten with beta=0 on the first tile!
  for (size_t l = 0; l < L; l++) {
    memset(gbuf + ws->b_off[l], 0, nn.biases[l].cols * sizeof(nn_real));
  }

  nn_real *base = ws->dp_buf + (size_t)tid * ws->dp_thread_stride;
  nn_real *act_ptrs[NN_MAX_LAYERS];
  size_t act_lds[NN_MAX_LAYERS];
  size_t pos = 0;
  for (size_t l = 1; l <= L; l++) {
    size_t ld = NN_PAD(nn.acts[l].cols);
    act_ptrs[l] = base + pos;
    act_lds[l] = ld;
    pos += c->tile * ld;
  }
  size_t d_ld = NN_PAD(ws->max_w);
  nn_real *d0 = base + pos; pos += c->tile * d_ld;
  nn_real *d1 = base + pos;

  bool first_tile = true;
  for (size_t off = b0; off < b1; off += c->tile) {
    size_t m = b1 - off < c->tile ? b1 - off : c->tile;
    const nn_real *in_p = &mat_at(c->in, off, 0);
    const nn_real *out_p = &mat_at(c->out, off, 0);

    // Forward
    for (size_t l = 0; l < L; l++) {
      const nn_real *ap = (l == 0) ? in_p : act_ptrs[l];
      size_t ldap = (l == 0) ? c->in.stride : act_lds[l];
      Mat w = nn.weights[l];
      nn_real *an = act_ptrs[l + 1];
      size_t ldan = act_lds[l + 1];
      NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)m, (int)w.cols, (int)w.rows,
                    NN_REAL_C(1.0), ap, (int)ldap,
                    w.s, (int)w.stride,
                    NN_REAL_C(0.0), an, (int)ldan);
      if (l + 1 < L || nn.loss == NN_LOSS_MSE) {
        nn__bias_act_inplace(an, m, w.cols, ldan, nn.biases[l].s, nn.act);
      }
    }

    // Output loss + delta + dB[L-1]
    nn_real *d_cur = d0;
    nn_real *d_nxt = d1;
    nn_real *db_last = gbuf + ws->b_off[L - 1];
    if (nn.loss == NN_LOSS_SOFTMAX_CE) {
      cost += nn__softmax_ce_bwd(act_ptrs[L], act_lds[L], nn.biases[L - 1].s,
                                 out_p, c->out.stride, d_cur, d_ld, db_last, m, nn.acts[L].cols);
    } else {
      cost += nn__mse_bwd(act_ptrs[L], act_lds[L], out_p, c->out.stride,
                          d_cur, d_ld, db_last, m, nn.acts[L].cols, nn.act);
    }

    // Backward
    nn_real beta_w = first_tile ? NN_REAL_C(0.0) : NN_REAL_C(1.0);
    for (size_t l = L; l > 0; l--) {
      const nn_real *ap = (l == 1) ? in_p : act_ptrs[l - 1];
      size_t ldap = (l == 1) ? c->in.stride : act_lds[l - 1];
      Mat w = nn.weights[l - 1];
      nn_real *dw = gbuf + ws->w_off[l - 1];

      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)w.rows, (int)w.cols, (int)m,
                    NN_REAL_C(1.0), ap, (int)ldap,
                    d_cur, (int)d_ld,
                    beta_w, dw, (int)w.cols);

      if (l > 1) {
        NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                      (int)m, (int)w.rows, (int)w.cols,
                      NN_REAL_C(1.0), d_cur, (int)d_ld,
                      w.s, (int)w.stride,
                      NN_REAL_C(0.0), d_nxt, (int)d_ld);
        nn__dact_and_db(d_nxt, d_ld, ap, ldap, gbuf + ws->b_off[l - 2], m, w.rows, nn.act);
        nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
      }
    }
    first_tile = false;
  }
  ws->dp_cost[tid] = cost;
}

struct nn__ReduceCtx {
  nNet ng;
  struct nn__Workspace *ws;
  int nt;
  nn_real inv_b;
};

static void nn__reduce_range(const nn_real *grad_base, size_t p_pad, int nt,
                             size_t s0, size_t s1, nn_real *dst, nn_real inv_b) {
  size_t len = s1 - s0;
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vinv = _mm256_set1_ps(inv_b);
  for (; j + 8 <= len; j += 8) {
    __m256 acc = _mm256_loadu_ps(grad_base + s0 + j);
    for (int t = 1; t < nt; t++) {
      acc = _mm256_add_ps(acc, _mm256_loadu_ps(grad_base + (size_t)t * p_pad + s0 + j));
    }
    _mm256_storeu_ps(dst + j, _mm256_mul_ps(acc, vinv));
  }
#endif
  for (; j < len; j++) {
    nn_real acc = grad_base[s0 + j];
    for (int t = 1; t < nt; t++) acc += grad_base[(size_t)t * p_pad + s0 + j];
    dst[j] = acc * inv_b;
  }
}

static void nn__reduce_worker(int tid, int nt, void *vctx) {
  struct nn__ReduceCtx *c = (struct nn__ReduceCtx *)vctx;
  struct nn__Workspace *ws = c->ws;
  size_t p0 = (ws->total_p * (size_t)tid) / (size_t)nt;
  size_t p1 = (ws->total_p * (size_t)(tid + 1)) / (size_t)nt;
  if (p0 >= p1) return;

  for (size_t l = 0; l < c->ng.l; l++) {
    size_t wlen = c->ng.weights[l].rows * c->ng.weights[l].cols;
    size_t ws0 = ws->w_off[l], ws1 = ws0 + wlen;
    size_t lo = ws0 > p0 ? ws0 : p0;
    size_t hi = ws1 < p1 ? ws1 : p1;
    if (lo < hi) {
      nn__reduce_range(ws->dp_grad, ws->p_pad, c->nt, lo, hi,
                       c->ng.weights[l].s + (lo - ws0), c->inv_b);
    }
    size_t blen = c->ng.biases[l].cols;
    size_t bs0 = ws->b_off[l], bs1 = bs0 + blen;
    lo = bs0 > p0 ? bs0 : p0;
    hi = bs1 < p1 ? bs1 : p1;
    if (lo < hi) {
      nn__reduce_range(ws->dp_grad, ws->p_pad, c->nt, lo, hi,
                       c->ng.biases[l].s + (lo - bs0), c->inv_b);
    }
  }
}

// Regime 2: Intra-op slab-parallel
struct nn__SpFwdCtx {
  const nn_real *A;
  size_t lda;
  const nn_real *W;
  size_t ldw;
  const nn_real *b;
  nn_real *Z;
  size_t ldz;
  size_t B, n_in, n_out;
  nnAct act;
  bool do_act;
  bool split_rows;
};

static void nn__sp_fwd_worker(int tid, int nt, void *vctx) {
  struct nn__SpFwdCtx *c = (struct nn__SpFwdCtx *)vctx;
  if (c->split_rows) {
    size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
    size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
    if (b0 >= b1) return;
    size_t m = b1 - b0;
    nn_real *zp = c->Z + b0 * c->ldz;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  (int)m, (int)c->n_out, (int)c->n_in,
                  NN_REAL_C(1.0), c->A + b0 * c->lda, (int)c->lda,
                  c->W, (int)c->ldw, NN_REAL_C(0.0), zp, (int)c->ldz);
    if (c->do_act) nn__bias_act_inplace(zp, m, c->n_out, c->ldz, c->b, c->act);
  } else {
    size_t j0 = (c->n_out * (size_t)tid) / (size_t)nt;
    size_t j1 = (c->n_out * (size_t)(tid + 1)) / (size_t)nt;
    if (j0 >= j1) return;
    size_t n = j1 - j0;
    nn_real *zp = c->Z + j0;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  (int)c->B, (int)n, (int)c->n_in,
                  NN_REAL_C(1.0), c->A, (int)c->lda,
                  c->W + j0, (int)c->ldw, NN_REAL_C(0.0), zp, (int)c->ldz);
    if (c->do_act) nn__bias_act_inplace(zp, c->B, n, c->ldz, c->b + j0, c->act);
  }
}

struct nn__SpLossCtx {
  const nn_real *A;
  size_t lda;
  const nn_real *b;
  const nn_real *Y;
  size_t ldy;
  nn_real *D;
  size_t ldd;
  nn_real *db_base;
  size_t db_ld;
  size_t B, n_out;
  nnAct act;
  nnLoss loss;
  double partial[NN_MAX_THREADS];
};

static void nn__sp_loss_worker(int tid, int nt, void *vctx) {
  struct nn__SpLossCtx *c = (struct nn__SpLossCtx *)vctx;
  size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
  size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
  nn_real *db = c->db_base + (size_t)tid * c->db_ld;
  memset(db, 0, c->n_out * sizeof(nn_real));
  if (b0 >= b1) { c->partial[tid] = 0.0; return; }
  if (c->loss == NN_LOSS_SOFTMAX_CE) {
    c->partial[tid] = nn__softmax_ce_bwd(c->A + b0 * c->lda, c->lda, c->b,
                                         c->Y + b0 * c->ldy, c->ldy,
                                         c->D + b0 * c->ldd, c->ldd,
                                         db, b1 - b0, c->n_out);
  } else {
    c->partial[tid] = nn__mse_bwd(c->A + b0 * c->lda, c->lda,
                                  c->Y + b0 * c->ldy, c->ldy,
                                  c->D + b0 * c->ldd, c->ldd,
                                  db, b1 - b0, c->n_out, c->act);
  }
}

struct nn__SpDwCtx {
  const nn_real *A;
  size_t lda;
  const nn_real *D;
  size_t ldd;
  nn_real *dW;
  size_t ldw;
  size_t B, n_in, n_out;
  nn_real inv_b;
  bool split_in;
};

static void nn__sp_dw_worker(int tid, int nt, void *vctx) {
  struct nn__SpDwCtx *c = (struct nn__SpDwCtx *)vctx;
  if (c->split_in) {
    size_t i0 = (c->n_in * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n_in * (size_t)(tid + 1)) / (size_t)nt;
    if (i0 >= i1) return;
    NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                  (int)(i1 - i0), (int)c->n_out, (int)c->B,
                  c->inv_b, c->A + i0, (int)c->lda,
                  c->D, (int)c->ldd,
                  NN_REAL_C(0.0), c->dW + i0 * c->ldw, (int)c->ldw);
  } else {
    size_t j0 = (c->n_out * (size_t)tid) / (size_t)nt;
    size_t j1 = (c->n_out * (size_t)(tid + 1)) / (size_t)nt;
    if (j0 >= j1) return;
    NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                  (int)c->n_in, (int)(j1 - j0), (int)c->B,
                  c->inv_b, c->A, (int)c->lda,
                  c->D + j0, (int)c->ldd,
                  NN_REAL_C(0.0), c->dW + j0, (int)c->ldw);
  }
}

struct nn__SpDzCtx {
  const nn_real *D_cur;
  size_t ldd;
  const nn_real *W;
  size_t ldw;
  const nn_real *A_prev;
  size_t ldap;
  nn_real *D_prev;
  nn_real *db_base;
  size_t db_ld;
  size_t B, n_in, n_out;
  nnAct act;
  bool split_rows;
};

static void nn__sp_dz_worker(int tid, int nt, void *vctx) {
  struct nn__SpDzCtx *c = (struct nn__SpDzCtx *)vctx;
  nn_real *db = c->db_base + (size_t)tid * c->db_ld;
  if (c->split_rows) {
    memset(db, 0, c->n_in * sizeof(nn_real));
    size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
    size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
    if (b0 >= b1) return;
    size_t m = b1 - b0;
    nn_real *dp = c->D_prev + b0 * c->ldd;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)m, (int)c->n_in, (int)c->n_out,
                  NN_REAL_C(1.0), c->D_cur + b0 * c->ldd, (int)c->ldd,
                  c->W, (int)c->ldw, NN_REAL_C(0.0), dp, (int)c->ldd);
    nn__dact_and_db(dp, c->ldd, c->A_prev + b0 * c->ldap, c->ldap, db, m, c->n_in, c->act);
  } else {
    size_t i0 = (c->n_in * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n_in * (size_t)(tid + 1)) / (size_t)nt;
    if (i0 >= i1) return;
    size_t n = i1 - i0;
    nn_real *db_disjoint = c->db_base;
    memset(db_disjoint + i0, 0, n * sizeof(nn_real));
    nn_real *dp = c->D_prev + i0;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)c->B, (int)n, (int)c->n_out,
                  NN_REAL_C(1.0), c->D_cur, (int)c->ldd,
                  c->W + i0 * c->ldw, (int)c->ldw, NN_REAL_C(0.0), dp, (int)c->ldd);
    nn__dact_and_db(dp, c->ldd, c->A_prev + i0, c->ldap, db_disjoint + i0, c->B, n, c->act);
  }
}

static inline void nn__reduce_db(nn_real *dst, const nn_real *db_base, size_t db_ld,
                                 int nt, size_t n, nn_real inv_b, bool split_rows) {
  if (!split_rows) return;
  for (size_t j = 0; j < n; j++) {
    nn_real s = db_base[j];
    for (int t = 1; t < nt; t++) s += db_base[(size_t)t * db_ld + j];
    dst[j] = s * inv_b;
  }
}

double nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(nnInput(nn).cols == in.cols);
  assert(nnOutput(nn).cols == out.cols);
  assert(nn.l <= NN_MAX_LAYERS);

  nn__pool_ensure();
  struct nn__Workspace *ws = nn.ws;
  size_t B = in.rows;
  size_t L = nn.l;
  int T = nn__pool.n_threads;
  size_t P = ws->total_p;
  nn_real inv_b = (nn_real)(1.0 / (double)B);

  // Single-thread fast path (no reduction buffer needed)
  if (T <= 1 || B == 1) {
    size_t tile = ws->max_w <= 128 ? 128 : 64;
    if (tile > B) tile = B;
    nn__ws_ensure_dp(ws, nn, 1, tile);
    nn_real *act_ptrs[NN_MAX_LAYERS];
    size_t act_lds[NN_MAX_LAYERS];
    size_t pos = 0;
    for (size_t l = 1; l <= L; l++) {
      size_t ld = NN_PAD(nn.acts[l].cols);
      act_ptrs[l] = ws->dp_buf + pos;
      act_lds[l] = ld;
      pos += tile * ld;
    }
    size_t d_ld = NN_PAD(ws->max_w);
    nn_real *d0 = ws->dp_buf + pos; pos += tile * d_ld;
    nn_real *d1 = ws->dp_buf + pos;
    for (size_t l = 0; l < L; l++) memset(ng.biases[l].s, 0, ng.biases[l].cols * sizeof(nn_real));

    double cost = 0.0;
    bool first_tile = true;
    for (size_t off = 0; off < B; off += tile) {
      size_t m = B - off < tile ? B - off : tile;
      const nn_real *in_p = &mat_at(in, off, 0);
      const nn_real *out_p = &mat_at(out, off, 0);
      for (size_t l = 0; l < L; l++) {
        const nn_real *ap = (l == 0) ? in_p : act_ptrs[l];
        size_t ldap = (l == 0) ? in.stride : act_lds[l];
        Mat w = nn.weights[l];
        nn_real *an = act_ptrs[l + 1];
        size_t ldan = act_lds[l + 1];
        NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                      (int)m, (int)w.cols, (int)w.rows,
                      NN_REAL_C(1.0), ap, (int)ldap, w.s, (int)w.stride,
                      NN_REAL_C(0.0), an, (int)ldan);
        if (l + 1 < L || nn.loss == NN_LOSS_MSE) {
          nn__bias_act_inplace(an, m, w.cols, ldan, nn.biases[l].s, nn.act);
        }
      }
      nn_real *d_cur = d0, *d_nxt = d1;
      if (nn.loss == NN_LOSS_SOFTMAX_CE) {
        cost += nn__softmax_ce_bwd(act_ptrs[L], act_lds[L], nn.biases[L - 1].s,
                                   out_p, out.stride, d_cur, d_ld, ng.biases[L - 1].s, m, nn.acts[L].cols);
      } else {
        cost += nn__mse_bwd(act_ptrs[L], act_lds[L], out_p, out.stride,
                            d_cur, d_ld, ng.biases[L - 1].s, m, nn.acts[L].cols, nn.act);
      }
      nn_real alpha_w = (m == B) ? inv_b : NN_REAL_C(1.0);
      nn_real beta_w = first_tile ? NN_REAL_C(0.0) : NN_REAL_C(1.0);
      for (size_t l = L; l > 0; l--) {
        const nn_real *ap = (l == 1) ? in_p : act_ptrs[l - 1];
        size_t ldap = (l == 1) ? in.stride : act_lds[l - 1];
        Mat w = nn.weights[l - 1];
        NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                      (int)w.rows, (int)w.cols, (int)m,
                      alpha_w, ap, (int)ldap, d_cur, (int)d_ld,
                      beta_w, ng.weights[l - 1].s, (int)ng.weights[l - 1].stride);
        if (l > 1) {
          NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)m, (int)w.rows, (int)w.cols,
                        NN_REAL_C(1.0), d_cur, (int)d_ld, w.s, (int)w.stride,
                        NN_REAL_C(0.0), d_nxt, (int)d_ld);
          nn__dact_and_db(d_nxt, d_ld, ap, ldap, ng.biases[l - 2].s, m, w.rows, nn.act);
          nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
        }
      }
      first_tile = false;
    }
    if (B > tile) {
      for (size_t l = 0; l < L; l++) {
        NN_CBLAS_SCAL((int)(ng.weights[l].rows * ng.weights[l].cols), inv_b, ng.weights[l].s, 1);
      }
    }
    for (size_t l = 0; l < L; l++) {
      NN_CBLAS_SCAL((int)ng.biases[l].cols, inv_b, ng.biases[l].s, 1);
    }
    return cost / (double)B;
  }

  // Regime selector:
  // Regime 1 (data-parallel): best when batch is big enough and per-thread grads fit in L3 (<=12 MiB)
  bool use_dp = (B >= (size_t)T * 8) &&
                (P * sizeof(nn_real) * (size_t)T <= 12u * 1024u * 1024u) &&
                (B >= (size_t)T * 16 || P <= 65536u);

  if (use_dp) {
    size_t tile = ws->max_w <= 128 ? 128 : 64;
    nn__ws_ensure_dp(ws, nn, T, tile);
    struct nn__DpCtx ctx = {nn, in, out, tile};
    nn__pool_run(nn__dp_worker, &ctx);

    struct nn__ReduceCtx rctx = {ng, ws, T, inv_b};
    if (P >= 32768u) nn__pool_run(nn__reduce_worker, &rctx);
    else nn__reduce_worker(0, 1, &rctx);

    double total_cost = 0.0;
    for (int t = 0; t < T; t++) total_cost += ws->dp_cost[t];
    return total_cost / (double)B;
  }

  // Regime 2: Intra-op slab-parallel
  nn__ws_ensure_sp(ws, nn, B, T);
  nn_real *act_ptrs[NN_MAX_LAYERS];
  size_t act_lds[NN_MAX_LAYERS];
  size_t pos = 0;
  for (size_t l = 1; l <= L; l++) {
    size_t ld = NN_PAD(nn.acts[l].cols);
    act_ptrs[l] = ws->sp_buf + pos;
    act_lds[l] = ld;
    pos += B * ld;
  }
  size_t d_ld = NN_PAD(ws->max_w);
  nn_real *d0 = ws->sp_buf + pos; pos += B * d_ld;
  nn_real *d1 = ws->sp_buf + pos;
  size_t db_ld = NN_PAD(ws->max_w);
  bool split_rows = (B >= (size_t)T * 2);

  for (size_t l = 0; l < L; l++) {
    struct nn__SpFwdCtx fctx = {
      .A = (l == 0) ? in.s : act_ptrs[l],
      .lda = (l == 0) ? in.stride : act_lds[l],
      .W = nn.weights[l].s,
      .ldw = nn.weights[l].stride,
      .b = nn.biases[l].s,
      .Z = act_ptrs[l + 1],
      .ldz = act_lds[l + 1],
      .B = B,
      .n_in = nn.weights[l].rows,
      .n_out = nn.weights[l].cols,
      .act = nn.act,
      .do_act = (l + 1 < L || nn.loss == NN_LOSS_MSE),
      .split_rows = split_rows
    };
    nn__pool_run(nn__sp_fwd_worker, &fctx);
  }

  nn_real *d_cur = d0, *d_nxt = d1;
  struct nn__SpLossCtx lctx = {
    .A = act_ptrs[L], .lda = act_lds[L],
    .b = nn.biases[L - 1].s,
    .Y = out.s, .ldy = out.stride,
    .D = d_cur, .ldd = d_ld,
    .db_base = ws->sp_db, .db_ld = db_ld,
    .B = B, .n_out = nn.acts[L].cols,
    .act = nn.act, .loss = nn.loss
  };
  nn__pool_run(nn__sp_loss_worker, &lctx);
  double cost = 0.0;
  for (int t = 0; t < T; t++) cost += lctx.partial[t];
  nn__reduce_db(ng.biases[L - 1].s, ws->sp_db, db_ld, T, nn.acts[L].cols, inv_b, true);

  for (size_t l = L; l > 0; l--) {
    Mat w = nn.weights[l - 1];
    struct nn__SpDwCtx wctx = {
      .A = (l == 1) ? in.s : act_ptrs[l - 1],
      .lda = (l == 1) ? in.stride : act_lds[l - 1],
      .D = d_cur, .ldd = d_ld,
      .dW = ng.weights[l - 1].s, .ldw = ng.weights[l - 1].stride,
      .B = B, .n_in = w.rows, .n_out = w.cols,
      .inv_b = inv_b,
      .split_in = (w.rows >= w.cols)
    };
    nn__pool_run(nn__sp_dw_worker, &wctx);

    if (l > 1) {
      struct nn__SpDzCtx zctx = {
        .D_cur = d_cur, .ldd = d_ld,
        .W = w.s, .ldw = w.stride,
        .A_prev = act_ptrs[l - 1], .ldap = act_lds[l - 1],
        .D_prev = d_nxt,
        .db_base = ws->sp_db, .db_ld = db_ld,
        .B = B, .n_in = w.rows, .n_out = w.cols,
        .act = nn.act,
        .split_rows = split_rows
      };
      nn__pool_run(nn__sp_dz_worker, &zctx);
      if (split_rows) {
        nn__reduce_db(ng.biases[l - 2].s, ws->sp_db, db_ld, T, w.rows, inv_b, true);
      } else {
        for (size_t j = 0; j < w.rows; j++) ng.biases[l - 2].s[j] = ws->sp_db[j] * inv_b;
      }
      nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
    }
  }
  return cost / (double)B;
}

// ---- Reference Backprop ----

void nnBackprop(nNet nn, nNet ng, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(nnInput(nn).cols == in.cols);
  assert(nnOutput(nn).cols == out.cols);
  size_t n = in.rows;
  nnNull(ng);
  for (size_t i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);
    for (size_t j = 0; j < nn.l; j++) {
      matFill(ng.acts[j], NN_REAL_C(0.0));
    }
    if (nn.loss == NN_LOSS_SOFTMAX_CE) {
      double sum_y = 0.0;
      for (size_t j = 0; j < out.cols; j++) sum_y += (double)mat_at(out, i, j);
      for (size_t j = 0; j < out.cols; j++) {
        mat_at(nnOutput(ng), 0, j) = (nn_real)((double)mat_at(nnOutput(nn), 0, j) * sum_y - (double)mat_at(out, i, j));
      }
    } else {
      for (size_t j = 0; j < out.cols; j++) {
        mat_at(nnOutput(ng), 0, j) = NN_REAL_C(2.0) * (mat_at(nnOutput(nn), 0, j) - mat_at(out, i, j));
      }
    }
    for (size_t l = nn.l; l > 0; l--) {
      for (size_t j = 0; j < nn.acts[l].cols; j++) {
        nn_real a = mat_at(nn.acts[l], 0, j);
        nn_real dz;
        if (l == nn.l && nn.loss == NN_LOSS_SOFTMAX_CE) {
          dz = mat_at(ng.acts[l], 0, j);
        } else if (nn.act == NN_ACT_RELU) {
          dz = a > NN_REAL_C(0.0) ? mat_at(ng.acts[l], 0, j) : NN_REAL_C(0.0);
        } else {
          dz = mat_at(ng.acts[l], 0, j) * a * (NN_REAL_C(1.0) - a);
        }
        mat_at(ng.biases[l - 1], 0, j) += dz;
        for (size_t k = 0; k < nn.acts[l - 1].cols; k++) {
          nn_real pa = mat_at(nn.acts[l - 1], 0, k);
          nn_real w = mat_at(nn.weights[l - 1], k, j);
          mat_at(ng.weights[l - 1], k, j) += dz * pa;
          mat_at(ng.acts[l - 1], 0, k) += dz * w;
        }
      }
    }
  }
  nn_real alpha = (nn_real)(1.0 / (double)n);
  for (size_t i = 0; i < ng.l; i++) {
    NN_CBLAS_SCAL((int)(ng.weights[i].rows * ng.weights[i].cols), alpha, ng.weights[i].s, 1);
    NN_CBLAS_SCAL((int)(ng.biases[i].rows * ng.biases[i].cols), alpha, ng.biases[i].s, 1);
  }
}

// ---- Stochastic Mini-Batching (O(N) index permutation + parallel gather) ----

struct nn__GatherCtx {
  Mat data;
  const uint32_t *perm;
  nn_real *dst_in;
  nn_real *dst_out;
  size_t in_cols, out_cols, batch;
};

static void nn__gather_worker(int tid, int nt, void *vctx) {
  struct nn__GatherCtx *c = (struct nn__GatherCtx *)vctx;
  size_t i0 = (c->batch * (size_t)tid) / (size_t)nt;
  size_t i1 = (c->batch * (size_t)(tid + 1)) / (size_t)nt;
  size_t in_bytes = c->in_cols * sizeof(nn_real);
  size_t out_bytes = c->out_cols * sizeof(nn_real);
  for (size_t i = i0; i < i1; i++) {
    const nn_real *src = &mat_at(c->data, c->perm[i], 0);
    memcpy(c->dst_in + i * c->in_cols, src, in_bytes);
    memcpy(c->dst_out + i * c->out_cols, src + c->in_cols, out_bytes);
  }
}

double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter) {
  size_t in_cols = nnInput(nn).cols;
  size_t out_cols = nnOutput(nn).cols;
  assert(data.cols == in_cols + out_cols);
  assert(batch > 0 && batch <= data.rows);

  struct nn__Workspace *ws = nn.ws;
  size_t per_epoch = data.rows / batch;
  size_t b = iter % per_epoch;

  if (ws->perm_n != data.rows || ws->perm_src != data.s) {
    free(ws->perm);
    ws->perm = malloc(data.rows * sizeof(uint32_t));
    assert(ws->perm != NULL);
    for (size_t i = 0; i < data.rows; i++) ws->perm[i] = (uint32_t)i;
    ws->perm_n = data.rows;
    ws->perm_src = data.s;
  }
  if (b == 0 && data.rows >= 2) {
    for (size_t i = data.rows - 1; i > 0; i--) {
      size_t j = (size_t)(nn__rng_next() % (i + 1));
      uint32_t tmp = ws->perm[i];
      ws->perm[i] = ws->perm[j];
      ws->perm[j] = tmp;
    }
  }

  if (ws->batch_cap < batch) {
    free(ws->batch_in);
    free(ws->batch_out);
    ws->batch_in = nn__alloc64(batch * in_cols * sizeof(nn_real));
    ws->batch_out = nn__alloc64(batch * out_cols * sizeof(nn_real));
    ws->batch_cap = batch;
  }

  nn__pool_ensure();
  struct nn__GatherCtx gctx = {data, ws->perm + b * batch, ws->batch_in, ws->batch_out, in_cols, out_cols, batch};
  if (batch >= 256 && nn__pool.n_threads > 1) nn__pool_run(nn__gather_worker, &gctx);
  else nn__gather_worker(0, 1, &gctx);

  Mat s_in = {.rows = batch, .cols = in_cols, .stride = in_cols, .s = ws->batch_in};
  Mat s_out = {.rows = batch, .cols = out_cols, .stride = out_cols, .s = ws->batch_out};
  return nnOptimisedBackprop(nn, ng, s_in, s_out);
}

// ---- Optimizers (AVX2 + Parallel) ----

struct nn__SgdCtx {
  nn_real *p;
  const nn_real *g;
  size_t n;
  nn_real r;
};

static void nn__sgd_worker(int tid, int nt, void *vctx) {
  struct nn__SgdCtx *c = (struct nn__SgdCtx *)vctx;
  size_t i0 = (c->n * (size_t)tid) / (size_t)nt;
  size_t i1 = (c->n * (size_t)(tid + 1)) / (size_t)nt;
  size_t j = i0;
#ifdef NN_USE_AVX2_F32
  __m256 vr = _mm256_set1_ps(c->r);
  for (; j + 8 <= i1; j += 8) {
    __m256 vp = _mm256_loadu_ps(c->p + j);
    __m256 vg = _mm256_loadu_ps(c->g + j);
    _mm256_storeu_ps(c->p + j, _mm256_fnmadd_ps(vr, vg, vp));
  }
#endif
  for (; j < i1; j++) c->p[j] -= c->r * c->g[j];
}

void nnLearn(nNet nn, nNet ng, double r) {
  nn__pool_ensure();
  bool par = (nn.ws->total_p >= 65536u && nn__pool.n_threads > 1);
  nn_real rf = (nn_real)r;
  for (size_t i = 0; i < nn.l; i++) {
    struct nn__SgdCtx wc = {nn.weights[i].s, ng.weights[i].s,
                            nn.weights[i].rows * nn.weights[i].cols, rf};
    if (par && wc.n >= 32768u) nn__pool_run(nn__sgd_worker, &wc);
    else nn__sgd_worker(0, 1, &wc);
    struct nn__SgdCtx bc = {nn.biases[i].s, ng.biases[i].s, nn.biases[i].cols, rf};
    nn__sgd_worker(0, 1, &bc);
  }
}

struct nn__AdamCtx {
  nn_real *p;
  const nn_real *g;
  nn_real *v;
  nn_real *m;
  size_t n;
  nn_real b1, b2, omb1, omb2, alpha_t, eps_hat;
};

static void nn__adam_worker(int tid, int nt, void *vctx) {
  struct nn__AdamCtx *c = (struct nn__AdamCtx *)vctx;
  size_t i0 = (c->n * (size_t)tid) / (size_t)nt;
  size_t i1 = (c->n * (size_t)(tid + 1)) / (size_t)nt;
  size_t j = i0;
#ifdef NN_USE_AVX2_F32
  const __m256 vb1 = _mm256_set1_ps(c->b1);
  const __m256 vb2 = _mm256_set1_ps(c->b2);
  const __m256 vom1 = _mm256_set1_ps(c->omb1);
  const __m256 vom2 = _mm256_set1_ps(c->omb2);
  const __m256 vat = _mm256_set1_ps(c->alpha_t);
  const __m256 veps = _mm256_set1_ps(c->eps_hat);
  for (; j + 16 <= i1; j += 16) {
    __m256 g0 = _mm256_loadu_ps(c->g + j);
    __m256 g1 = _mm256_loadu_ps(c->g + j + 8);
    __m256 v0 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g0, g0), _mm256_mul_ps(vb2, _mm256_loadu_ps(c->v + j)));
    __m256 v1 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g1, g1), _mm256_mul_ps(vb2, _mm256_loadu_ps(c->v + j + 8)));
    __m256 m0 = _mm256_fmadd_ps(vom1, g0, _mm256_mul_ps(vb1, _mm256_loadu_ps(c->m + j)));
    __m256 m1 = _mm256_fmadd_ps(vom1, g1, _mm256_mul_ps(vb1, _mm256_loadu_ps(c->m + j + 8)));
    _mm256_storeu_ps(c->v + j, v0);
    _mm256_storeu_ps(c->v + j + 8, v1);
    _mm256_storeu_ps(c->m + j, m0);
    _mm256_storeu_ps(c->m + j + 8, m1);
    __m256 d0 = _mm256_div_ps(_mm256_mul_ps(vat, m0), _mm256_add_ps(_mm256_sqrt_ps(v0), veps));
    __m256 d1 = _mm256_div_ps(_mm256_mul_ps(vat, m1), _mm256_add_ps(_mm256_sqrt_ps(v1), veps));
    _mm256_storeu_ps(c->p + j, _mm256_sub_ps(_mm256_loadu_ps(c->p + j), d0));
    _mm256_storeu_ps(c->p + j + 8, _mm256_sub_ps(_mm256_loadu_ps(c->p + j + 8), d1));
  }
  for (; j + 8 <= i1; j += 8) {
    __m256 g0 = _mm256_loadu_ps(c->g + j);
    __m256 v0 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g0, g0), _mm256_mul_ps(vb2, _mm256_loadu_ps(c->v + j)));
    __m256 m0 = _mm256_fmadd_ps(vom1, g0, _mm256_mul_ps(vb1, _mm256_loadu_ps(c->m + j)));
    _mm256_storeu_ps(c->v + j, v0);
    _mm256_storeu_ps(c->m + j, m0);
    __m256 d0 = _mm256_div_ps(_mm256_mul_ps(vat, m0), _mm256_add_ps(_mm256_sqrt_ps(v0), veps));
    _mm256_storeu_ps(c->p + j, _mm256_sub_ps(_mm256_loadu_ps(c->p + j), d0));
  }
#endif
  for (; j < i1; j++) {
    nn_real gr = c->g[j];
    nn_real vv = c->b2 * c->v[j] + c->omb2 * gr * gr;
    nn_real mm = c->b1 * c->m[j] + c->omb1 * gr;
    c->v[j] = vv;
    c->m[j] = mm;
    c->p[j] -= (c->alpha_t * mm) / (c->eps_hat + NN_SQRT(vv));
  }
}

void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter) {
  double c1 = 1.0 - pow(b1, iter + 1);
  double c2 = 1.0 - pow(b2, iter + 1);
  double sqrt_c2 = sqrt(c2);
  nn_real alpha_t = (nn_real)(r * sqrt_c2 / c1);
  nn_real eps_hat = (nn_real)(eps * sqrt_c2);
  nn_real b1r = (nn_real)b1, b2r = (nn_real)b2;
  nn_real omb1 = (nn_real)(1.0 - b1), omb2 = (nn_real)(1.0 - b2);

  nn__pool_ensure();
  bool par = (nn.ws->total_p >= 65536u && nn__pool.n_threads > 1);
  for (size_t i = 0; i < nn.l; i++) {
    struct nn__AdamCtx wc = {nn.weights[i].s, ng.weights[i].s, v.weights[i].s, m.weights[i].s,
                             nn.weights[i].rows * nn.weights[i].cols,
                             b1r, b2r, omb1, omb2, alpha_t, eps_hat};
    if (par && wc.n >= 32768u) nn__pool_run(nn__adam_worker, &wc);
    else nn__adam_worker(0, 1, &wc);
    struct nn__AdamCtx bc = {nn.biases[i].s, ng.biases[i].s, v.biases[i].s, m.biases[i].s,
                             nn.biases[i].cols,
                             b1r, b2r, omb1, omb2, alpha_t, eps_hat};
    nn__adam_worker(0, 1, &bc);
  }
}

// ---- Serialization (v2 + legacy v1 FP64 backward compatibility) ----

static bool nn__writeMat(Mat m, FILE *out) {
  for (size_t i = 0; i < m.rows; i++) {
    if (fwrite(&mat_at(m, i, 0), sizeof(nn_real), m.cols, out) != m.cols) return false;
  }
  return true;
}

static bool nn__readMatConvert(Mat m, FILE *in, uint8_t file_dtype) {
  if (file_dtype == sizeof(nn_real)) {
    for (size_t i = 0; i < m.rows; i++) {
      if (fread(&mat_at(m, i, 0), sizeof(nn_real), m.cols, in) != m.cols) return false;
    }
    return true;
  }
  if (file_dtype == 8) {
    double *tmp = malloc(m.cols * sizeof(double));
    if (!tmp) return false;
    bool ok = true;
    for (size_t i = 0; ok && i < m.rows; i++) {
      if (fread(tmp, sizeof(double), m.cols, in) != m.cols) { ok = false; break; }
      for (size_t j = 0; j < m.cols; j++) mat_at(m, i, j) = (nn_real)tmp[j];
    }
    free(tmp);
    return ok;
  }
  if (file_dtype == 4) {
    float *tmp = malloc(m.cols * sizeof(float));
    if (!tmp) return false;
    bool ok = true;
    for (size_t i = 0; ok && i < m.rows; i++) {
      if (fread(tmp, sizeof(float), m.cols, in) != m.cols) { ok = false; break; }
      for (size_t j = 0; j < m.cols; j++) mat_at(m, i, j) = (nn_real)tmp[j];
    }
    free(tmp);
    return ok;
  }
  return false;
}

// v2 format: "nn.h.m2\0" (8B) | meta[4] {dtype_bytes, act, loss, 0} | size_t l | size_t arch[l] | weights... | biases...
bool nnSave(nNet nn, FILE *out) {
  if (!out) return false;
  char magic[8] = {0};
  memcpy(magic, NN_MAGIC_V2, strlen(NN_MAGIC_V2));
  uint8_t meta[4] = {(uint8_t)sizeof(nn_real), (uint8_t)nn.act, (uint8_t)nn.loss, 0};
  size_t l = nn.l + 1;
  if (fwrite(magic, 1, 8, out) != 8) return false;
  if (fwrite(meta, 1, 4, out) != 4) return false;
  if (fwrite(&l, sizeof(l), 1, out) != 1) return false;
  for (size_t i = 0; i < l; i++) {
    size_t a = nn.acts[i].cols;
    if (fwrite(&a, sizeof(a), 1, out) != 1) return false;
  }
  for (size_t i = 0; i < nn.l; i++) {
    if (!nn__writeMat(nn.weights[i], out)) return false;
  }
  for (size_t i = 0; i < nn.l; i++) {
    if (!nn__writeMat(nn.biases[i], out)) return false;
  }
  return fflush(out) == 0 && !ferror(out);
}

bool nnLoad(FILE *in, nNet *out) {
  if (!in || !out) return false;

  char magic[8];
  if (fread(magic, 1, 8, in) != 8) return false;

  uint8_t file_dtype = 8;
  nnAct act = NN_ACT_SIGMOID;
  nnLoss loss = NN_LOSS_MSE;

  char v2_magic[8] = {0};
  memcpy(v2_magic, NN_MAGIC_V2, strlen(NN_MAGIC_V2));
  if (memcmp(magic, v2_magic, 8) == 0) {
    uint8_t meta[4];
    if (fread(meta, 1, 4, in) != 4) return false;
    file_dtype = meta[0];
    if (file_dtype != 4 && file_dtype != 8) return false;
    if (meta[1] > NN_ACT_RELU || meta[2] > NN_LOSS_SOFTMAX_CE) return false;
    act = (nnAct)meta[1];
    loss = (nnLoss)meta[2];
  } else if (memcmp(magic, NN_MAGIC_V1, 8) != 0) {
    return false;
  }

  size_t l;
  if (fread(&l, sizeof(l), 1, in) != 1) return false;
  if (l < 2 || l > NN_MAX_LAYERS) return false;

  size_t *arch = malloc(l * sizeof(*arch));
  if (!arch) return false;
  bool ok = fread(arch, sizeof(*arch), l, in) == l;
  for (size_t i = 0; ok && i < l; i++) {
    if (arch[i] == 0 || arch[i] > NN_MAX_WIDTH) ok = false;
  }
  if (!ok) {
    free(arch);
    return false;
  }

  nNet nn = nnAllocEx(arch, l, act, loss);
  free(arch);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMatConvert(nn.weights[i], in, file_dtype);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMatConvert(nn.biases[i], in, file_dtype);
  if (!ok) {
    nnFree(nn);
    return false;
  }
  *out = nn;
  return true;
}

#endif // nn_core
