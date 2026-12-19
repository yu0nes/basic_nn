// Unit tests for nn.h. Built with ASan/UBSan by `make test`.
#define nn_core
#include "../nn.h"

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
  } while (0)

typedef void (*BackpropFn)(nNet, nNet, Mat, Mat);
static void optimised(nNet nn, nNet ng, Mat in, Mat out){ nnOptimisedBackprop(nn, ng, in, out); }

// Max relative error between analytic and finite-difference gradients.
static double gradcheck(BackpropFn bp, size_t *arch, size_t l){
  nNet nn = nnAlloc(arch, l), ng = nnAlloc(arch, l);
  nnRand(nn);
  for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], -0.5, 0.5);
  Mat in = matAlloc(5, arch[0]), out = matAlloc(5, arch[l-1]);
  matRand(in, 0, 1);
  matRand(out, 0, 1);
  bp(nn, ng, in, out);

  double maxrel = 0, h = 1e-6;
  for (size_t L = 0; L < nn.l; L++) {
    Mat params[2] = {nn.weights[L], nn.biases[L]};
    Mat grads[2] = {ng.weights[L], ng.biases[L]};
    for (int p = 0; p < 2; p++) {
      for (size_t k = 0; k < params[p].rows*params[p].cols; k++) {
        double *w = &params[p].s[k], o = *w;
        *w = o + h; double cp = nnCost(nn, in, out);
        *w = o - h; double cm = nnCost(nn, in, out);
        *w = o;
        double num = (cp - cm)/(2*h), ana = grads[p].s[k];
        double rel = fabs(num - ana)/fmax(1e-5, fabs(num) + fabs(ana));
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
      double e = gradcheck(fns[f].fn, archs[a].arch, archs[a].l);
      printf("  %-20s arch %zu: max rel err %.2e\n", fns[f].name, a, e);
      CHECK(e < 1e-5, "%s gradient mismatch on arch %zu (%.2e)", fns[f].name, a, e);
    }
  }
}

static void test_cost_returned(void){
  size_t arch[] = {4, 6, 3};
  nNet nn = nnAlloc(arch, 3), ng = nnAlloc(arch, 3);
  nnRand(nn);
  Mat in = matAlloc(7, 4), out = matAlloc(7, 3);
  matRand(in, 0, 1); matRand(out, 0, 1);
  double c1 = nnCost(nn, in, out), c2 = nnOptimisedBackprop(nn, ng, in, out);
  CHECK(fabs(c1 - c2) < 1e-12, "backprop cost %f != nnCost %f", c2, c1);
  nnFree(nn); nnFree(ng); matFree(in); matFree(out);
}

static void test_mat_helpers(void){
  Mat m = matAlloc(3, 4);
  matFill(m, 1.5);
  for (size_t i = 0; i < 12; i++) CHECK(m.s[i] == 1.5, "matFill wrote %g", m.s[i]);

  Mat r = matAlloc(1, 5000);
  matRand(r, 2, 3);
  double mn = 1e9, mx = -1e9;
  for (size_t i = 0; i < r.cols; i++) { mn = fmin(mn, r.s[i]); mx = fmax(mx, r.s[i]); }
  CHECK(mn >= 2 && mx <= 3 && mx - mn > 0.9, "matRand range [%f, %f]", mn, mx);

  // strided views: copy a 2x2 block out of the middle of a 3x4 matrix
  for (size_t i = 0; i < 12; i++) m.s[i] = i;
  Mat view = {.rows = 2, .cols = 2, .stride = 4, .s = &mat_at(m, 1, 1)};
  Mat dst = matAlloc(2, 2);
  matCopy(dst, view);
  CHECK(dst.s[0] == 5 && dst.s[1] == 6 && dst.s[2] == 9 && dst.s[3] == 10,
        "matCopy strided got %g %g %g %g", dst.s[0], dst.s[1], dst.s[2], dst.s[3]);
  matFill(view, -1);
  CHECK(m.s[4] == 4 && m.s[5] == -1 && m.s[7] == 7 && m.s[10] == -1, "matFill strided overwrote neighbours");

  Mat full = matSlice(m, 3, 0);
  CHECK(full.rows == 3, "full slice");
  Mat last = matSlice(m, 1, 2);
  CHECK(last.s == &mat_at(m, 2, 0), "last-row slice");

  Mat row = matAlloc(1, 4);
  row.s[0] = 0.1; row.s[1] = 0.7; row.s[2] = 0.6; row.s[3] = 0.2;
  CHECK(matArgmax(row) == 1, "matArgmax");

  // matProd overwrites and agrees with BLAS
  Mat a = matAlloc(3, 4), b = matAlloc(4, 2), p1 = matAlloc(3, 2), p2 = matAlloc(3, 2);
  matRand(a, -1, 1); matRand(b, -1, 1);
  matFill(p1, 123); matFill(p2, 123);
  matProd(p1, a, b); matProd_t(p2, a, b);
  for (size_t i = 0; i < 6; i++) CHECK(fabs(p1.s[i] - p2.s[i]) < 1e-12, "matProd != matProd_t");

  // shuffleRows on a strided view keeps rows intact and leaves the hidden column alone
  Mat big = matAlloc(50, 3);
  for (size_t i = 0; i < 50; i++) { mat_at(big, i, 0) = i; mat_at(big, i, 1) = 2*i; mat_at(big, i, 2) = -7; }
  Mat v2 = {.rows = 50, .cols = 2, .stride = 3, .s = big.s};
  shuffleRows(v2);
  double sum = 0;
  for (size_t i = 0; i < 50; i++) {
    CHECK(mat_at(big, i, 1) == 2*mat_at(big, i, 0), "row split by shuffle");
    CHECK(mat_at(big, i, 2) == -7, "shuffle touched column outside view");
    sum += mat_at(big, i, 0);
  }
  CHECK(sum == 49*50/2, "shuffle lost rows");

  matFree(m); matFree(r); matFree(dst); matFree(row); matFree(a); matFree(b);
  matFree(p1); matFree(p2); matFree(big);
}

static void test_save_load(void){
  size_t arch[] = {5, 7, 3};
  nNet nn = nnAlloc(arch, 3);
  nnRand(nn);
  for (size_t i = 0; i < nn.l; i++) matRand(nn.biases[i], -1, 1);

  FILE *f = tmpfile();
  CHECK(nnSave(nn, f), "nnSave failed");
  long size = ftell(f);
  rewind(f);
  nNet loaded;
  CHECK(nnLoad(f, &loaded), "nnLoad failed");
  CHECK(loaded.l == nn.l, "layer count");
  for (size_t i = 0; i < nn.l; i++) {
    CHECK(memcmp(loaded.weights[i].s, nn.weights[i].s, nn.weights[i].rows*nn.weights[i].cols*sizeof(double)) == 0, "weights %zu", i);
    CHECK(memcmp(loaded.biases[i].s, nn.biases[i].s, nn.biases[i].cols*sizeof(double)) == 0, "biases %zu", i);
  }
  nnFree(loaded);

  // every truncation must fail cleanly (no hang, no crash)
  rewind(f);
  char *buf = malloc(size);
  CHECK(fread(buf, 1, size, f) == (size_t)size, "re-read");
  fclose(f);
  int bad = 0;
  for (long cut = 0; cut < size; cut++) {
    FILE *t = tmpfile();
    fwrite(buf, 1, cut, t);
    rewind(t);
    nNet x;
    if (nnLoad(t, &x)) { bad++; nnFree(x); }
    fclose(t);
  }
  CHECK(bad == 0, "%d truncated files loaded successfully", bad);

  // wrong magic
  buf[0] = 'X';
  FILE *t = tmpfile();
  fwrite(buf, 1, size, t);
  rewind(t);
  nNet x;
  CHECK(!nnLoad(t, &x), "bad magic accepted");
  fclose(t);
  CHECK(!nnLoad(NULL, &x), "NULL file accepted");

  free(buf);
  nnFree(nn);
}

static void test_stochastic(void){
  size_t arch[] = {2, 4, 1};
  nNet nn = nnAlloc(arch, 3), ng = nnAlloc(arch, 3);
  nnRand(nn);
  Mat data = matAlloc(10, 3); // 10 rows, batch 3 -> 3 batches/epoch, 1 leftover row
  matRand(data, 0, 1);
  for (size_t it = 0; it < 20; it++) {
    double c = nnStocBackprop(nn, ng, data, 3, it);
    CHECK(c >= 0 && isfinite(c), "batch cost %f", c);
  }
  double c = nnStocBackprop(nn, ng, data, 10, 0); // full-batch
  CHECK(isfinite(c), "full batch");
  nnFree(nn); nnFree(ng); matFree(data);
}

int main(void){
  srand(42);
  printf("gradients:\n");
  test_gradients();
  test_cost_returned();
  test_mat_helpers();
  test_save_load();
  test_stochastic();
  if (failures) {
    printf("%d check(s) FAILED\n", failures);
    return 1;
  }
  printf("all tests passed\n");
  return 0;
}
