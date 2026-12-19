// Unit tests for nn.h. Built with ASan/UBSan by `make test` (FP32) and `make test-double` (FP64).
#define nn_core
#include "../nn.h"

#ifdef NN_DOUBLE
  #define FD_H      1e-6
  #define GRAD_TOL  1e-5
  #define EQ_TOL    1e-11
  #define COST_TOL  1e-12
#else
  #define FD_H      2e-3
  #define GRAD_TOL  3e-2
  #define EQ_TOL    1e-4
  #define COST_TOL  1e-4
#endif

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
  } while (0)

// Reference scalar backprop oracle (supports all 4 activations & both losses)
static void ref_backprop(nNet nn, nNet ng, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  size_t n = in.rows;
  size_t L = nn.l;
  nnNull(ng);

  Mat *z_buf = (Mat *)malloc(sizeof(Mat) * (L + 1));
  Mat *a_buf = (Mat *)malloc(sizeof(Mat) * (L + 1));
  Mat *d_buf = (Mat *)malloc(sizeof(Mat) * (L + 1));
  for (size_t l = 0; l <= L; l++) {
    z_buf[l] = matAlloc(1, nn.acts[l].cols);
    a_buf[l] = matAlloc(1, nn.acts[l].cols);
    d_buf[l] = matAlloc(1, nn.acts[l].cols);
  }

  for (size_t i = 0; i < n; i++) {
    matCopy(a_buf[0], matRow(in, i));
    for (size_t l = 0; l < L; l++) {
      for (size_t j = 0; j < nn.weights[l].cols; j++) {
        double acc = (double)nn.biases[l].s[j];
        for (size_t k = 0; k < nn.weights[l].rows; k++) {
          acc += (double)a_buf[l].s[k] * (double)mat_at(nn.weights[l], k, j);
        }
        z_buf[l + 1].s[j] = (nn_real)acc;
      }
      if (l + 1 == L && nn.loss == NN_LOSS_SOFTMAX_CE) {
        nn_real mx = z_buf[L].s[0];
        for (size_t j = 1; j < nn.acts[L].cols; j++) if (z_buf[L].s[j] > mx) mx = z_buf[L].s[j];
        double sum = 0.0;
        for (size_t j = 0; j < nn.acts[L].cols; j++) sum += exp((double)(z_buf[L].s[j] - mx));
        for (size_t j = 0; j < nn.acts[L].cols; j++) a_buf[L].s[j] = (nn_real)(exp((double)(z_buf[L].s[j] - mx)) / sum);
      } else {
        for (size_t j = 0; j < nn.acts[l + 1].cols; j++) {
          a_buf[l + 1].s[j] = nn__act_scalar(z_buf[l + 1].s[j], nn.act);
        }
      }
    }

    for (size_t l = 0; l < L; l++) matFill(d_buf[l], NN_REAL_C(0.0));
    if (nn.loss == NN_LOSS_SOFTMAX_CE) {
      double sum_y = 0.0;
      for (size_t j = 0; j < out.cols; j++) sum_y += (double)mat_at(out, i, j);
      for (size_t j = 0; j < out.cols; j++) {
        d_buf[L].s[j] = (nn_real)((double)a_buf[L].s[j] * sum_y - (double)mat_at(out, i, j));
      }
    } else {
      for (size_t j = 0; j < out.cols; j++) {
        d_buf[L].s[j] = NN_REAL_C(2.0) * (a_buf[L].s[j] - mat_at(out, i, j));
      }
    }

    for (size_t l = L; l > 0; l--) {
      for (size_t j = 0; j < nn.acts[l].cols; j++) {
        nn_real dz;
        if (l == L && nn.loss == NN_LOSS_SOFTMAX_CE) {
          dz = d_buf[l].s[j];
        } else {
          nn_real az = nn__act_needs_z(nn.act) ? z_buf[l].s[j] : a_buf[l].s[j];
          dz = d_buf[l].s[j] * nn__dact_scalar(az, nn.act);
        }
        ng.biases[l - 1].s[j] += dz;
        for (size_t k = 0; k < nn.acts[l - 1].cols; k++) {
          mat_at(ng.weights[l - 1], k, j) += dz * a_buf[l - 1].s[k];
          d_buf[l - 1].s[k] += dz * mat_at(nn.weights[l - 1], k, j);
        }
      }
    }
  }

  nn_real alpha = (nn_real)(1.0 / (double)n);
  for (size_t k = 0; k < ng.param_padded; k++) ng.param_data[k] *= alpha;
  for (size_t l = 0; l <= L; l++) { matFree(z_buf[l]); matFree(a_buf[l]); matFree(d_buf[l]); }
  free(z_buf); free(a_buf); free(d_buf);
}

static double max_net_diff(nNet a, nNet b) {
  double mx = 0.0;
  for (size_t l = 0; l < a.l; l++) {
    for (size_t k = 0; k < a.weights[l].rows * a.weights[l].cols; k++) {
      double d = fabs((double)a.weights[l].s[k] - (double)b.weights[l].s[k]);
      if (d > mx) mx = d;
    }
    for (size_t k = 0; k < a.biases[l].cols; k++) {
      double d = fabs((double)a.biases[l].s[k] - (double)b.biases[l].s[k]);
      if (d > mx) mx = d;
    }
  }
  return mx;
}

static double gradcheck(size_t *arch, size_t l, nnAct act, nnLoss loss) {
  nNet nn = nnAllocEx(arch, l, act, loss), ng = nnAllocEx(arch, l, act, loss);
  nnRand(nn);
  for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.4), NN_REAL_C(0.4));
  Mat in = matAlloc(5, arch[0]), out = matAlloc(5, arch[l - 1]);
  matRand(in, NN_REAL_C(-0.5), NN_REAL_C(0.5));
  matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));
  nnBackprop(nn, ng, in, out);

  double maxrel = 0, h = FD_H;
  for (size_t L = 0; L < nn.l; L++) {
    Mat params[2] = {nn.weights[L], nn.biases[L]};
    Mat grads[2] = {ng.weights[L], ng.biases[L]};
    for (int p = 0; p < 2; p++) {
      for (size_t k = 0; k < params[p].rows * params[p].cols; k++) {
        nn_real *w = &params[p].s[k], o = *w;
        *w = (nn_real)((double)o + h); double cp = nnCost(nn, in, out);
        *w = (nn_real)((double)o - h); double cm = nnCost(nn, in, out);
        *w = o;
        double num = (cp - cm) / (2 * h), ana = (double)grads[p].s[k];
        double rel = fabs(num - ana) / fmax(1e-3, fabs(num) + fabs(ana));
        if (rel > maxrel) maxrel = rel;
      }
    }
  }
  nnFree(nn); nnFree(ng); matFree(in); matFree(out);
  return maxrel;
}

static void test_gradients_all_configs(void) {
  nnAct acts[] = {NN_ACT_SIGMOID, NN_ACT_RELU, NN_ACT_SILU, NN_ACT_GELU};
  nnLoss losses[] = {NN_LOSS_MSE, NN_LOSS_SOFTMAX_CE};
  const char *aname[] = {"Sig", "ReLU", "SiLU", "GELU"};
  const char *lname[] = {"MSE", "SoftmaxCE"};
  size_t arch[] = {6, 10, 8, 4};

  for (int a = 0; a < 4; a++) {
    for (int l = 0; l < 2; l++) {
      nNet nn = nnAllocEx(arch, 4, acts[a], losses[l]);
      nNet ng_ref = nnAllocEx(arch, 4, acts[a], losses[l]);
      nNet ng_opt = nnAllocEx(arch, 4, acts[a], losses[l]);
      nnRand(nn);
      for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.3), NN_REAL_C(0.3));
      Mat in = matAlloc(9, arch[0]), out = matAlloc(9, arch[3]);
      matRand(in, NN_REAL_C(-1.0), NN_REAL_C(1.0));
      matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));

      ref_backprop(nn, ng_ref, in, out);
      double c_opt = nnBackprop(nn, ng_opt, in, out);
      double c_ref = nnCost(nn, in, out);
      double diff = max_net_diff(ng_ref, ng_opt);
      printf("  %-4s+%-9s ref-vs-opt: grad=%.2e cost=%.2e\n",
             aname[a], lname[l], diff, fabs(c_opt - c_ref));
      CHECK(diff < EQ_TOL, "%s+%s opt!=ref (%.2e)", aname[a], lname[l], diff);
      CHECK(fabs(c_opt - c_ref) < COST_TOL, "%s+%s cost mismatch (%.2e)", aname[a], lname[l], fabs(c_opt - c_ref));

      if (acts[a] != NN_ACT_RELU) {
        double e = gradcheck(arch, 4, acts[a], losses[l]);
        printf("  %-4s+%-9s gradcheck:  max rel err %.2e\n", aname[a], lname[l], e);
        CHECK(e < GRAD_TOL, "%s+%s gradcheck failed (%.2e)", aname[a], lname[l], e);
      }
      nnFree(nn); nnFree(ng_ref); nnFree(ng_opt); matFree(in); matFree(out);
    }
  }
}

static void test_parallel_regimes(void) {
  nnAct acts[] = {NN_ACT_SIGMOID, NN_ACT_RELU, NN_ACT_SILU, NN_ACT_GELU};
  nnLoss losses[] = {NN_LOSS_MSE, NN_LOSS_SOFTMAX_CE, NN_LOSS_SOFTMAX_CE, NN_LOSS_MSE};

  for (int cfg = 0; cfg < 4; cfg++) {
    // 1) Regime 1 (DP) and Regime 2 (split_rows)
    size_t arch[] = {16, 32, 16, 4};
    nNet nn = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nNet ng1 = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nNet ng4 = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nnRand(nn);
    for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.2), NN_REAL_C(0.2));

    Mat in_dp = matAlloc(160, arch[0]), out_dp = matAlloc(160, arch[3]);
    matRand(in_dp, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out_dp, NN_REAL_C(0.0), NN_REAL_C(1.0));
    nnSetNumThreads(1);
    double c1 = nnBackprop(nn, ng1, in_dp, out_dp);
    nnSetNumThreads(4);
    double c4 = nnBackprop(nn, ng4, in_dp, out_dp);
    double d_dp = max_net_diff(ng1, ng4);
    CHECK(fabs(c1 - c4) < COST_TOL, "Regime 1 cost mismatch %.2e", fabs(c1 - c4));
    CHECK(d_dp < EQ_TOL, "Regime 1 grad mismatch %.2e", d_dp);

    Mat in_sp = matAlloc(12, arch[0]), out_sp = matAlloc(12, arch[3]);
    matRand(in_sp, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out_sp, NN_REAL_C(0.0), NN_REAL_C(1.0));
    nnSetNumThreads(1);
    c1 = nnBackprop(nn, ng1, in_sp, out_sp);
    nnSetNumThreads(4);
    c4 = nnBackprop(nn, ng4, in_sp, out_sp);
    double d_sp = max_net_diff(ng1, ng4);
    CHECK(fabs(c1 - c4) < COST_TOL, "Regime 2 rows cost mismatch %.2e", fabs(c1 - c4));
    CHECK(d_sp < EQ_TOL, "Regime 2 rows grad mismatch %.2e", d_sp);
    matFree(in_dp); matFree(out_dp); matFree(in_sp); matFree(out_sp);
    nnFree(nn); nnFree(ng1); nnFree(ng4);

    // 2) Regime 2 split_cols (wide layer: N=192 > B=12 and N >= T*32)
    size_t warch[] = {16, 192, 192, 8};
    nNet wnn = nnAllocEx(warch, 4, acts[cfg], losses[cfg]);
    nNet wng1 = nnAllocEx(warch, 4, acts[cfg], losses[cfg]);
    nNet wng4 = nnAllocEx(warch, 4, acts[cfg], losses[cfg]);
    nnRand(wnn);
    Mat in_c = matAlloc(12, warch[0]), out_c = matAlloc(12, warch[3]);
    matRand(in_c, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out_c, NN_REAL_C(0.0), NN_REAL_C(1.0));
    nnSetNumThreads(1);
    c1 = nnBackprop(wnn, wng1, in_c, out_c);
    nnSetNumThreads(4);
    c4 = nnBackprop(wnn, wng4, in_c, out_c);
    double d_sc = max_net_diff(wng1, wng4);
    CHECK(fabs(c1 - c4) < COST_TOL, "Regime 2 cols cost mismatch %.2e", fabs(c1 - c4));
    CHECK(d_sc < EQ_TOL, "Regime 2 cols grad mismatch %.2e", d_sc);
    printf("  parallel cfg %d: DP=%.2e R2_rows=%.2e R2_cols=%.2e\n", cfg, d_dp, d_sp, d_sc);
    matFree(in_c); matFree(out_c);
    nnFree(wnn); nnFree(wng1); nnFree(wng4);
  }
  nnSetNumThreads(0);
}

static void test_fused_adamw(void) {
  size_t archs[2][4] = {{16, 32, 16, 4}, {16, 192, 192, 8}};
  size_t batches[3] = {160, 12, 12}; // DP, R2_rows, R2_cols
  int threads_list[3] = {1, 4, 4};

  for (int tcase = 0; tcase < 3; tcase++) {
    size_t *arch = archs[tcase == 2 ? 1 : 0];
    size_t B = batches[tcase];
    nnSetNumThreads(threads_list[tcase]);
    nNet a = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet b = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet ng = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet va = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet ma = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet vb = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nNet mb = nnAllocEx(arch, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
    nnRand(a);
    memcpy(b.param_data, a.param_data, a.param_padded * sizeof(nn_real));
    nnNull(va); nnNull(ma); nnNull(vb); nnNull(mb);

    Mat in = matAlloc(B, arch[0]), out = matAlloc(B, arch[3]);
    matRand(in, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));

    double ca = nnBackprop(a, ng, in, out);
    nnAdamWLearn(a, ng, va, ma, 0.9, 0.99, 0.005, 1e-8, 0.01, 2);
    double cb = nnStepAdamW(b, vb, mb, in, out, 0.9, 0.99, 0.005, 1e-8, 0.01, 2);
    double d = max_net_diff(a, b);
    printf("  fused AdamW case %d: cost_diff=%.2e param_diff=%.2e\n", tcase, fabs(ca - cb), d);
    CHECK(fabs(ca - cb) < COST_TOL, "fused AdamW cost mismatch");
    CHECK(d < EQ_TOL, "fused AdamW param mismatch %.2e", d);

    matFree(in); matFree(out);
    nnFree(a); nnFree(b); nnFree(ng); nnFree(va); nnFree(ma); nnFree(vb); nnFree(mb);
  }
  nnSetNumThreads(0);
}

#ifdef NN_USE_AVX2_F32
static void test_fused_gemm_avx2(void) {
  size_t Ms[] = {1, 5, 6, 7, 13, 32};
  size_t Ns[] = {1, 7, 10, 16, 17, 33, 64};
  size_t Ks[] = {1, 9, 32};
  double mx = 0.0;
  for (size_t im = 0; im < 6; im++) {
    for (size_t in = 0; in < 7; in++) {
      for (size_t ik = 0; ik < 3; ik++) {
        size_t M = Ms[im], N = Ns[in], K = Ks[ik];
        Mat A = matAlloc(M, K), B = matAlloc(K, N), bias = matAlloc(1, N), C = matAlloc(M, N);
        matRand(A, -1.0f, 1.0f);
        matRand(B, -1.0f, 1.0f);
        matRand(bias, -0.5f, 0.5f);
        nn__sgemm_fused_avx2(A.s, A.stride, B.s, B.stride, bias.s, C.s, C.stride, NULL, 0, M, N, K, NN_ACT_SILU, true);
        for (size_t i = 0; i < M; i++) {
          for (size_t j = 0; j < N; j++) {
            float acc = bias.s[j];
            for (size_t k = 0; k < K; k++) acc += mat_at(A, i, k) * mat_at(B, k, j);
            float ref = nn__act_scalar(acc, NN_ACT_SILU);
            double d = fabs((double)mat_at(C, i, j) - (double)ref);
            if (d > mx) mx = d;
          }
        }
        matFree(A); matFree(B); matFree(bias); matFree(C);
      }
    }
  }
  printf("  fused 6x16 GEMM max err: %.2e\n", mx);
  CHECK(mx < 1e-4, "fused 6x16 GEMM max err %.2e", mx);
}
#endif

static void test_llm_primitives(void) {
  // 1. nnArena
  nnArena ar = nnArenaInit(4096);
  void *p1 = nnArenaAlloc(&ar, 17);
  void *p2 = nnArenaAlloc(&ar, 128);
  CHECK(((uintptr_t)p1 % 64) == 0 && ((uintptr_t)p2 % 64) == 0 && p1 != p2, "nnArena alignment");
  nnArenaReset(&ar);
  CHECK(ar.off == 0, "nnArenaReset");
  nnArenaFree(&ar);

  // 2. nnGemvNT
  size_t M = 259, K = 301;
  Mat W = matAlloc(M, K), x = matAlloc(1, K), b = matAlloc(1, M), y = matAlloc(1, M);
  matRand(W, NN_REAL_C(-0.5), NN_REAL_C(0.5));
  matRand(x, NN_REAL_C(-1.0), NN_REAL_C(1.0));
  matRand(b, NN_REAL_C(-0.2), NN_REAL_C(0.2));
  nnGemvNT(M, K, W.s, W.stride, x.s, b.s, y.s);
  double mx = 0.0;
  for (size_t i = 0; i < M; i++) {
    double acc = (double)b.s[i];
    for (size_t k = 0; k < K; k++) acc += (double)mat_at(W, i, k) * (double)x.s[k];
    double d = fabs(acc - (double)y.s[i]);
    if (d > mx) mx = d;
  }
  printf("  nnGemvNT max err: %.2e\n", mx);
  CHECK(mx < EQ_TOL, "nnGemvNT max err %.2e", mx);
  matFree(W); matFree(x); matFree(b); matFree(y);

  // 3. nnRmsNorm
  size_t D = 131;
  Mat rx = matAlloc(1, D), g = matAlloc(1, D), ro = matAlloc(1, D);
  matRand(rx, NN_REAL_C(-2.0), NN_REAL_C(2.0));
  matRand(g, NN_REAL_C(0.5), NN_REAL_C(1.5));
  nnRmsNorm(rx.s, g.s, ro.s, D, NN_REAL_C(1e-5));
  double ss = 0.0;
  for (size_t j = 0; j < D; j++) ss += (double)rx.s[j] * (double)rx.s[j];
  double inv = 1.0 / sqrt(ss / (double)D + 1e-5);
  mx = 0.0;
  for (size_t j = 0; j < D; j++) {
    double d = fabs((double)ro.s[j] - (double)rx.s[j] * inv * (double)g.s[j]);
    if (d > mx) mx = d;
  }
  printf("  nnRmsNorm max err: %.2e\n", mx);
  CHECK(mx < EQ_TOL, "nnRmsNorm max err %.2e", mx);
  matFree(rx); matFree(g); matFree(ro);

  // 4. nnSiluMul
  Mat gt = matAlloc(1, D), up = matAlloc(1, D), so = matAlloc(1, D);
  matRand(gt, NN_REAL_C(-3.0), NN_REAL_C(3.0));
  matRand(up, NN_REAL_C(-2.0), NN_REAL_C(2.0));
  nnSiluMul(gt.s, up.s, so.s, D);
  mx = 0.0;
  for (size_t j = 0; j < D; j++) {
    double ref = (double)gt.s[j] / (1.0 + exp(-(double)gt.s[j])) * (double)up.s[j];
    double d = fabs((double)so.s[j] - ref);
    if (d > mx) mx = d;
  }
  printf("  nnSiluMul max err: %.2e\n", mx);
  CHECK(mx < EQ_TOL, "nnSiluMul max err %.2e", mx);
  matFree(gt); matFree(up); matFree(so);

  // 5. nnSoftmaxCrossEntropySparse (finite-difference gradcheck)
  size_t B = 4, V = 19;
  Mat logits = matAlloc(B, V), dlogits = matAlloc(B, V);
  matRand(logits, NN_REAL_C(-2.0), NN_REAL_C(2.0));
  int32_t tgts[4] = {0, 5, 18, 7};
  double loss = nnSoftmaxCrossEntropySparse(logits.s, V, tgts, dlogits.s, V, B, V, NN_REAL_C(1.0));
  CHECK(isfinite(loss) && loss > 0.0, "sparse CE loss");
  double maxrel = 0.0, h = FD_H;
  for (size_t i = 0; i < B; i++) {
    for (size_t j = 0; j < V; j++) {
      nn_real o = mat_at(logits, i, j);
      mat_at(logits, i, j) = (nn_real)((double)o + h);
      double lp = nnSoftmaxCrossEntropySparse(logits.s, V, tgts, NULL, V, B, V, NN_REAL_C(1.0));
      mat_at(logits, i, j) = (nn_real)((double)o - h);
      double lm = nnSoftmaxCrossEntropySparse(logits.s, V, tgts, NULL, V, B, V, NN_REAL_C(1.0));
      mat_at(logits, i, j) = o;
      double num = (lp - lm) / (2.0 * h), ana = (double)mat_at(dlogits, i, j);
      double rel = fabs(num - ana) / fmax(1e-3, fabs(num) + fabs(ana));
      if (rel > maxrel) maxrel = rel;
    }
  }
  printf("  nnSparseCE gradcheck: max rel err %.2e\n", maxrel);
  CHECK(maxrel < GRAD_TOL, "sparse CE gradcheck %.2e", maxrel);
  matFree(logits); matFree(dlogits);
}

static void test_avx2_sigmoid(void) {
  size_t n = 2003;
  Mat m = matAlloc(1, n), ref = matAlloc(1, n);
  for (size_t i = 0; i < n; i++) {
    m.s[i] = (nn_real)(-80.0 + 160.0 * (double)i / (double)(n - 1));
    ref.s[i] = (nn_real)(1.0 / (1.0 + exp(-(double)m.s[i])));
  }
  matSig(m);
  double mx = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = fabs((double)m.s[i] - (double)ref.s[i]);
    if (d > mx) mx = d;
  }
  printf("  sigmoid max abs err: %.2e\n", mx);
  CHECK(mx < 1e-6, "matSig max abs err %.2e", mx);
  matFree(m); matFree(ref);
}

static void test_forward_batch(void) {
  size_t arch[] = {12, 16, 5};
  for (int cfg = 0; cfg < 2; cfg++) {
    nnLoss loss = cfg == 0 ? NN_LOSS_MSE : NN_LOSS_SOFTMAX_CE;
    nNet nn = nnAllocEx(arch, 3, cfg == 0 ? NN_ACT_SIGMOID : NN_ACT_RELU, loss);
    nnRand(nn);
    Mat in = matAlloc(37, 12), out = matAlloc(37, 5);
    matRand(in, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    nnForwardBatch(nn, in, out);
    double mx = 0.0;
    for (size_t i = 0; i < 37; i++) {
      matCopy(nnInput(nn), matRow(in, i));
      nnForward(nn);
      for (size_t j = 0; j < 5; j++) {
        double d = fabs((double)mat_at(out, i, j) - (double)mat_at(nnOutput(nn), 0, j));
        if (d > mx) mx = d;
      }
    }
    CHECK(mx < EQ_TOL, "nnForwardBatch cfg %d max err %.2e", cfg, mx);
    matFree(in); matFree(out); nnFree(nn);
  }
}

static void test_save_load(void) {
  size_t arch[] = {5, 7, 3};
  nNet nn = nnAllocEx(arch, 3, NN_ACT_GELU, NN_LOSS_SOFTMAX_CE);
  nnRand(nn);
  for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-1.0), NN_REAL_C(1.0));

  FILE *f = tmpfile();
  CHECK(nnSave(nn, f), "nnSave failed");
  long size = ftell(f);
  rewind(f);
  nNet loaded;
  CHECK(nnLoad(f, &loaded), "nnLoad failed");
  CHECK(loaded.l == nn.l && loaded.act == nn.act && loaded.loss == nn.loss, "v2 metadata mismatch");
  for (size_t i = 0; i < nn.l; i++) {
    CHECK(memcmp(loaded.weights[i].s, nn.weights[i].s, nn.weights[i].rows * nn.weights[i].cols * sizeof(nn_real)) == 0, "weights %zu", i);
    CHECK(memcmp(loaded.biases[i].s, nn.biases[i].s, nn.biases[i].cols * sizeof(nn_real)) == 0, "biases %zu", i);
  }
  nnFree(loaded);

  rewind(f);
  char *buf = (char *)malloc((size_t)size);
  CHECK(fread(buf, 1, (size_t)size, f) == (size_t)size, "re-read");
  fclose(f);
  int bad = 0;
  for (long cut = 0; cut < size; cut++) {
    FILE *t = tmpfile();
    fwrite(buf, 1, (size_t)cut, t);
    rewind(t);
    nNet x;
    if (nnLoad(t, &x)) { bad++; nnFree(x); }
    fclose(t);
  }
  CHECK(bad == 0, "%d truncated files loaded successfully", bad);
  free(buf);
  nnFree(nn);
}

static void test_save_load_legacy_v1(void) {
  FILE *f = tmpfile();
  size_t l = 3, arch[3] = {2, 3, 1};
  double w0[6] = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6};
  double w1[3] = {0.7, -0.8, 0.9};
  double b0[3] = {0.01, 0.02, 0.03};
  double b1[1] = {-0.05};
  fwrite("nn.h.mat", 1, 8, f);
  fwrite(&l, sizeof(l), 1, f);
  fwrite(arch, sizeof(size_t), 3, f);
  fwrite(w0, sizeof(double), 6, f);
  fwrite(w1, sizeof(double), 3, f);
  fwrite(b0, sizeof(double), 3, f);
  fwrite(b1, sizeof(double), 1, f);
  rewind(f);
  nNet nn;
  CHECK(nnLoad(f, &nn), "legacy v1 nnLoad failed");
  CHECK(nn.act == NN_ACT_SIGMOID && nn.loss == NN_LOSS_MSE, "legacy defaults");
  for (size_t k = 0; k < 6; k++) CHECK(fabs((double)nn.weights[0].s[k] - w0[k]) < 1e-6, "v1 w0[%zu]", k);
  nnFree(nn);
  fclose(f);
}

static void test_stochastic(void) {
  size_t arch[] = {2, 4, 1};
  nNet nn = nnAlloc(arch, 3), ng = nnAlloc(arch, 3);
  nNet v = nnAlloc(arch, 3), m = nnAlloc(arch, 3);
  nnRand(nn); nnNull(v); nnNull(m);
  Mat data = matAlloc(10, 3);
  matRand(data, NN_REAL_C(0.0), NN_REAL_C(1.0));
  for (size_t it = 0; it < 20; it++) {
    double c = nnStocBackprop(nn, ng, data, 3, it);
    CHECK(c >= 0 && isfinite(c), "batch cost %f", c);
  }
  double c = nnStocStepAdam(nn, v, m, data, 3, 0.9, 0.99, 0.01, 1e-8, 0);
  CHECK(isfinite(c), "stoc step adam");
  nnFree(nn); nnFree(ng); nnFree(v); nnFree(m); matFree(data);
}

int main(void) {
  nnSeed(42);
#ifdef NN_DOUBLE
  printf("=== Running nn.h tests (FP64 / NN_DOUBLE) ===\n");
#else
  printf("=== Running nn.h tests (FP32 / default) ===\n");
#endif
  printf("all (act, loss) configs:\n");
  test_gradients_all_configs();
  printf("parallel regimes:\n");
  test_parallel_regimes();
  printf("fused AdamW:\n");
  test_fused_adamw();
#ifdef NN_USE_AVX2_F32
  printf("fused 6x16 GEMM:\n");
  test_fused_gemm_avx2();
#endif
  printf("LLM primitives:\n");
  test_llm_primitives();
  printf("avx2 sigmoid:\n");
  test_avx2_sigmoid();
  test_forward_batch();
  test_save_load();
  test_save_load_legacy_v1();
  test_stochastic();
  if (failures) {
    printf("%d check(s) FAILED\n", failures);
    return 1;
  }
  printf("all tests passed\n");
  return 0;
}
