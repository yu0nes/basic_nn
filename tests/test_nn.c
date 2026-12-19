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

typedef void (*BackpropFn)(nNet, nNet, Mat, Mat);
static void optimised(nNet nn, nNet ng, Mat in, Mat out){ nnOptimisedBackprop(nn, ng, in, out); }

static double max_net_diff(nNet a, nNet b){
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

// Max relative error between analytic and finite-difference gradients.
static double gradcheck(BackpropFn bp, size_t *arch, size_t l, nnAct act, nnLoss loss){
  nNet nn = nnAllocEx(arch, l, act, loss), ng = nnAllocEx(arch, l, act, loss);
  nnRand(nn);
  for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.5), NN_REAL_C(0.5));
  Mat in = matAlloc(5, arch[0]), out = matAlloc(5, arch[l-1]);
  matRand(in, NN_REAL_C(0.0), NN_REAL_C(1.0));
  matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));
  bp(nn, ng, in, out);

  double maxrel = 0, h = FD_H;
  for (size_t L = 0; L < nn.l; L++) {
    Mat params[2] = {nn.weights[L], nn.biases[L]};
    Mat grads[2] = {ng.weights[L], ng.biases[L]};
    for (int p = 0; p < 2; p++) {
      for (size_t k = 0; k < params[p].rows*params[p].cols; k++) {
        nn_real *w = &params[p].s[k], o = *w;
        *w = (nn_real)((double)o + h); double cp = nnCost(nn, in, out);
        *w = (nn_real)((double)o - h); double cm = nnCost(nn, in, out);
        *w = o;
        double num = (cp - cm)/(2*h), ana = (double)grads[p].s[k];
        double rel = fabs(num - ana)/fmax(1e-3, fabs(num) + fabs(ana));
        if (rel > maxrel) maxrel = rel;
      }
    }
  }
  nnFree(nn); nnFree(ng); matFree(in); matFree(out);
  return maxrel;
}

static void test_gradients(void){
  size_t a1[] = {4, 3, 2};
  size_t a2[] = {3, 8, 8, 2};
  size_t a3[] = {6, 2, 5, 3};
  struct { size_t *arch; size_t l; } archs[] = {{a1, 3}, {a2, 4}, {a3, 4}};
  struct { const char *name; BackpropFn fn; } fns[] = {{"nnBackprop", nnBackprop}, {"nnOptimisedBackprop", optimised}};
  for (size_t f = 0; f < 2; f++) {
    for (size_t a = 0; a < 3; a++) {
      double e = gradcheck(fns[f].fn, archs[a].arch, archs[a].l, NN_ACT_SIGMOID, NN_LOSS_MSE);
      printf("  %-20s arch %zu: max rel err %.2e\n", fns[f].name, a, e);
      CHECK(e < GRAD_TOL, "%s gradient mismatch on arch %zu (%.2e)", fns[f].name, a, e);
    }
  }
}

static void test_gradients_all_configs(void){
  nnAct acts[] = {NN_ACT_SIGMOID, NN_ACT_RELU};
  nnLoss losses[] = {NN_LOSS_MSE, NN_LOSS_SOFTMAX_CE};
  const char *aname[] = {"Sig", "ReLU"};
  const char *lname[] = {"MSE", "SoftmaxCE"};
  size_t arch[] = {6, 10, 8, 4};

  for (int a = 0; a < 2; a++) {
    for (int l = 0; l < 2; l++) {
      nNet nn = nnAllocEx(arch, 4, acts[a], losses[l]);
      nNet ng_ref = nnAllocEx(arch, 4, acts[a], losses[l]);
      nNet ng_opt = nnAllocEx(arch, 4, acts[a], losses[l]);
      nnRand(nn);
      for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.3), NN_REAL_C(0.3));
      Mat in = matAlloc(9, arch[0]), out = matAlloc(9, arch[3]);
      matRand(in, NN_REAL_C(-1.0), NN_REAL_C(1.0));
      matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));

      nnBackprop(nn, ng_ref, in, out);
      double c_opt = nnOptimisedBackprop(nn, ng_opt, in, out);
      double c_ref = nnCost(nn, in, out);
      double diff = max_net_diff(ng_ref, ng_opt);
      printf("  %-4s+%-9s ref-vs-opt: grad=%.2e cost=%.2e\n",
             aname[a], lname[l], diff, fabs(c_opt - c_ref));
      CHECK(diff < EQ_TOL, "%s+%s opt!=ref (%.2e)", aname[a], lname[l], diff);
      CHECK(fabs(c_opt - c_ref) < COST_TOL, "%s+%s cost mismatch (%.2e)", aname[a], lname[l], fabs(c_opt - c_ref));

      // Also finite-diff gradcheck for smooth Sigmoid configs
      if (acts[a] == NN_ACT_SIGMOID) {
        double e = gradcheck(optimised, arch, 4, acts[a], losses[l]);
        printf("  %-4s+%-9s gradcheck:  max rel err %.2e\n", aname[a], lname[l], e);
        CHECK(e < GRAD_TOL, "%s+%s gradcheck failed (%.2e)", aname[a], lname[l], e);
      }

      nnFree(nn); nnFree(ng_ref); nnFree(ng_opt); matFree(in); matFree(out);
    }
  }
}

static void test_parallel_regimes(void){
  size_t arch[] = {16, 32, 16, 4};
  nnAct acts[] = {NN_ACT_SIGMOID, NN_ACT_RELU};
  nnLoss losses[] = {NN_LOSS_MSE, NN_LOSS_SOFTMAX_CE};

  for (int cfg = 0; cfg < 2; cfg++) {
    nNet nn = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nNet ng1 = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nNet ng4 = nnAllocEx(arch, 4, acts[cfg], losses[cfg]);
    nnRand(nn);
    for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], NN_REAL_C(-0.2), NN_REAL_C(0.2));

    // Regime 1: Data-parallel (B=160, T=4 -> B >= 8*T, small P)
    Mat in_dp = matAlloc(160, arch[0]), out_dp = matAlloc(160, arch[3]);
    matRand(in_dp, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out_dp, NN_REAL_C(0.0), NN_REAL_C(1.0));
    nnSetNumThreads(1);
    double c1 = nnOptimisedBackprop(nn, ng1, in_dp, out_dp);
    nnSetNumThreads(4);
    double c4 = nnOptimisedBackprop(nn, ng4, in_dp, out_dp);
    double d_dp = max_net_diff(ng1, ng4);
    CHECK(fabs(c1 - c4) < COST_TOL, "Regime 1 cost mismatch %.2e", fabs(c1 - c4));
    CHECK(d_dp < EQ_TOL, "Regime 1 grad mismatch %.2e", d_dp);

    // Regime 2: Slab-parallel (B=12, T=4 -> B < 8*T)
    Mat in_sp = matAlloc(12, arch[0]), out_sp = matAlloc(12, arch[3]);
    matRand(in_sp, NN_REAL_C(-1.0), NN_REAL_C(1.0));
    matRand(out_sp, NN_REAL_C(0.0), NN_REAL_C(1.0));
    nnSetNumThreads(1);
    c1 = nnOptimisedBackprop(nn, ng1, in_sp, out_sp);
    nnSetNumThreads(4);
    c4 = nnOptimisedBackprop(nn, ng4, in_sp, out_sp);
    double d_sp = max_net_diff(ng1, ng4);
    CHECK(fabs(c1 - c4) < COST_TOL, "Regime 2 cost mismatch %.2e", fabs(c1 - c4));
    CHECK(d_sp < EQ_TOL, "Regime 2 grad mismatch %.2e", d_sp);

    printf("  parallel cfg %d: Regime1=%.2e Regime2=%.2e\n", cfg, d_dp, d_sp);
    matFree(in_dp); matFree(out_dp); matFree(in_sp); matFree(out_sp);
    nnFree(nn); nnFree(ng1); nnFree(ng4);
  }
  nnSetNumThreads(0);
}

static void test_avx2_sigmoid(void){
  size_t n = 2003; // odd tail
  Mat m = matAlloc(1, n);
  for (size_t i = 0; i < n; i++) {
    m.s[i] = (nn_real)(-80.0 + 160.0 * (double)i / (double)(n - 1));
  }
  Mat ref = matAlloc(1, n);
  for (size_t i = 0; i < n; i++) {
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

static void test_forward_batch(void){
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

static void test_adam_vectorized(void){
  size_t arch[] = {256, 260, 10}; // >65536 params -> tests parallel + AVX2 + tail
  nNet nn = nnAlloc(arch, 3), nn_ref = nnAlloc(arch, 3);
  nNet ng = nnAlloc(arch, 3), v = nnAlloc(arch, 3), m = nnAlloc(arch, 3);
  nNet vr = nnAlloc(arch, 3), mr = nnAlloc(arch, 3);
  nnRand(nn);
  nnRand(ng);
  for (size_t l = 0; l < nn.l; l++) {
    matCopy(nn_ref.weights[l], nn.weights[l]);
    matCopy(nn_ref.biases[l], nn.biases[l]);
  }
  double b1 = 0.85, b2 = 0.99, r = 0.01, eps = 1e-8;
  int iter = 3;
  nnAdamLearn(nn, ng, v, m, b1, b2, r, eps, iter);

  double c1 = 1.0 - pow(b1, iter + 1), c2 = 1.0 - pow(b2, iter + 1);
  for (size_t l = 0; l < nn_ref.l; l++) {
    Mat ps[2] = {nn_ref.weights[l], nn_ref.biases[l]};
    Mat gs[2] = {ng.weights[l], ng.biases[l]};
    Mat vs[2] = {vr.weights[l], vr.biases[l]};
    Mat ms[2] = {mr.weights[l], mr.biases[l]};
    for (int t = 0; t < 2; t++) {
      for (size_t k = 0; k < ps[t].rows * ps[t].cols; k++) {
        double gr = (double)gs[t].s[k];
        double vv = b2 * (double)vs[t].s[k] + (1.0 - b2) * gr * gr;
        double mm = b1 * (double)ms[t].s[k] + (1.0 - b1) * gr;
        vs[t].s[k] = (nn_real)vv;
        ms[t].s[k] = (nn_real)mm;
        ps[t].s[k] = (nn_real)((double)ps[t].s[k] - r * (mm / c1) / (eps + sqrt(vv / c2)));
      }
    }
  }
  double d = max_net_diff(nn, nn_ref);
  printf("  adam max diff: %.2e\n", d);
  CHECK(d < EQ_TOL, "nnAdamLearn max diff %.2e", d);
  nnFree(nn); nnFree(nn_ref); nnFree(ng); nnFree(v); nnFree(m); nnFree(vr); nnFree(mr);
}

static void test_cost_returned(void){
  size_t arch[] = {4, 6, 3};
  nNet nn = nnAlloc(arch, 3), ng = nnAlloc(arch, 3);
  nnRand(nn);
  Mat in = matAlloc(7, 4), out = matAlloc(7, 3);
  matRand(in, NN_REAL_C(0.0), NN_REAL_C(1.0)); matRand(out, NN_REAL_C(0.0), NN_REAL_C(1.0));
  double c1 = nnCost(nn, in, out), c2 = nnOptimisedBackprop(nn, ng, in, out);
  CHECK(fabs(c1 - c2) < COST_TOL, "backprop cost %f != nnCost %f", c2, c1);
  nnFree(nn); nnFree(ng); matFree(in); matFree(out);
}

static void test_mat_helpers(void){
  Mat m = matAlloc(3, 4);
  matFill(m, NN_REAL_C(1.5));
  for (size_t i = 0; i < 12; i++) CHECK(m.s[i] == NN_REAL_C(1.5), "matFill wrote %g", (double)m.s[i]);

  Mat r = matAlloc(1, 5000);
  matRand(r, NN_REAL_C(2.0), NN_REAL_C(3.0));
  double mn = 1e9, mx = -1e9;
  for (size_t i = 0; i < r.cols; i++) { mn = fmin(mn, (double)r.s[i]); mx = fmax(mx, (double)r.s[i]); }
  CHECK(mn >= 2.0 && mx <= 3.0 && mx - mn > 0.9, "matRand range [%f, %f]", mn, mx);

  for (size_t i = 0; i < 12; i++) m.s[i] = (nn_real)i;
  Mat view = {.rows = 2, .cols = 2, .stride = 4, .s = &mat_at(m, 1, 1)};
  Mat dst = matAlloc(2, 2);
  matCopy(dst, view);
  CHECK(dst.s[0] == 5 && dst.s[1] == 6 && dst.s[2] == 9 && dst.s[3] == 10,
        "matCopy strided got %g %g %g %g", (double)dst.s[0], (double)dst.s[1], (double)dst.s[2], (double)dst.s[3]);
  matFill(view, NN_REAL_C(-1.0));
  CHECK(m.s[4] == 4 && m.s[5] == -1 && m.s[7] == 7 && m.s[10] == -1, "matFill strided overwrote neighbours");

  Mat full = matSlice(m, 3, 0);
  CHECK(full.rows == 3, "full slice");
  Mat last = matSlice(m, 1, 2);
  CHECK(last.s == &mat_at(m, 2, 0), "last-row slice");

  Mat row = matAlloc(1, 4);
  row.s[0] = NN_REAL_C(0.1); row.s[1] = NN_REAL_C(0.7); row.s[2] = NN_REAL_C(0.6); row.s[3] = NN_REAL_C(0.2);
  CHECK(matArgmax(row) == 1, "matArgmax");

  Mat a = matAlloc(3, 4), b = matAlloc(4, 2), p1 = matAlloc(3, 2), p2 = matAlloc(3, 2);
  matRand(a, NN_REAL_C(-1.0), NN_REAL_C(1.0)); matRand(b, NN_REAL_C(-1.0), NN_REAL_C(1.0));
  matFill(p1, NN_REAL_C(123.0)); matFill(p2, NN_REAL_C(123.0));
  matProd(p1, a, b); matProd_t(p2, a, b);
  for (size_t i = 0; i < 6; i++) CHECK(fabs((double)p1.s[i] - (double)p2.s[i]) < EQ_TOL, "matProd != matProd_t");

  Mat big = matAlloc(50, 3);
  for (size_t i = 0; i < 50; i++) { mat_at(big, i, 0) = (nn_real)i; mat_at(big, i, 1) = (nn_real)(2*i); mat_at(big, i, 2) = NN_REAL_C(-7.0); }
  Mat v2 = {.rows = 50, .cols = 2, .stride = 3, .s = big.s};
  shuffleRows(v2);
  double sum = 0;
  for (size_t i = 0; i < 50; i++) {
    CHECK(mat_at(big, i, 1) == 2*mat_at(big, i, 0), "row split by shuffle");
    CHECK(mat_at(big, i, 2) == -7, "shuffle touched column outside view");
    sum += (double)mat_at(big, i, 0);
  }
  CHECK(sum == 49*50/2, "shuffle lost rows");

  matFree(m); matFree(r); matFree(dst); matFree(row); matFree(a); matFree(b);
  matFree(p1); matFree(p2); matFree(big);
}

static void test_save_load(void){
  size_t arch[] = {5, 7, 3};
  nNet nn = nnAllocEx(arch, 3, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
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
    CHECK(memcmp(loaded.weights[i].s, nn.weights[i].s, nn.weights[i].rows*nn.weights[i].cols*sizeof(nn_real)) == 0, "weights %zu", i);
    CHECK(memcmp(loaded.biases[i].s, nn.biases[i].s, nn.biases[i].cols*sizeof(nn_real)) == 0, "biases %zu", i);
  }
  nnFree(loaded);

  // Every truncation must fail cleanly
  rewind(f);
  char *buf = malloc((size_t)size);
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

  // Wrong magic
  buf[0] = 'X';
  FILE *t = tmpfile();
  fwrite(buf, 1, (size_t)size, t);
  rewind(t);
  nNet x;
  CHECK(!nnLoad(t, &x), "bad magic accepted");
  fclose(t);
  CHECK(!nnLoad(NULL, &x), "NULL file accepted");

  free(buf);
  nnFree(nn);
}

static void test_save_load_legacy_v1(void){
  FILE *f = tmpfile();
  size_t l = 3;
  size_t arch[3] = {2, 3, 1};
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
  for (size_t k = 0; k < 3; k++) CHECK(fabs((double)nn.weights[1].s[k] - w1[k]) < 1e-6, "v1 w1[%zu]", k);
  for (size_t k = 0; k < 3; k++) CHECK(fabs((double)nn.biases[0].s[k] - b0[k]) < 1e-6, "v1 b0[%zu]", k);
  CHECK(fabs((double)nn.biases[1].s[0] - b1[0]) < 1e-6, "v1 b1[0]");
  nnFree(nn);
  fclose(f);
}

static void test_stochastic(void){
  size_t arch[] = {2, 4, 1};
  nNet nn = nnAlloc(arch, 3), ng = nnAlloc(arch, 3);
  nnRand(nn);
  Mat data = matAlloc(10, 3);
  matRand(data, NN_REAL_C(0.0), NN_REAL_C(1.0));
  for (size_t it = 0; it < 20; it++) {
    double c = nnStocBackprop(nn, ng, data, 3, it);
    CHECK(c >= 0 && isfinite(c), "batch cost %f", c);
  }
  double c = nnStocBackprop(nn, ng, data, 10, 0);
  CHECK(isfinite(c), "full batch");
  nnFree(nn); nnFree(ng); matFree(data);
}

int main(void){
  srand(42);
#ifdef NN_DOUBLE
  printf("=== Running nn.h tests (FP64 / NN_DOUBLE) ===\n");
#else
  printf("=== Running nn.h tests (FP32 / default) ===\n");
#endif
  printf("gradients:\n");
  test_gradients();
  printf("all (act, loss) configs:\n");
  test_gradients_all_configs();
  printf("parallel regimes:\n");
  test_parallel_regimes();
  printf("avx2 sigmoid:\n");
  test_avx2_sigmoid();
  test_forward_batch();
  printf("adam vectorized:\n");
  test_adam_vectorized();
  test_cost_returned();
  test_mat_helpers();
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
