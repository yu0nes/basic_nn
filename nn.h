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

#define mat_at(m, i, j) (m).s[(j)+(i)*((m).stride)]
#define nnInput(nn) (nn).acts[0]
#define nnOutput(nn) (nn).acts[(nn).l]

typedef struct{
  size_t rows, cols, stride;
  double *s;
}Mat;
Mat matAlloc(size_t rows, size_t cols);
void matFree(Mat m);
Mat matRow(Mat m, size_t i);
void printMat(Mat m);
void matSum(Mat dest, Mat a);
void matProd(Mat dest, Mat a, Mat b);   // dest = a*b (naive)
void matFill(Mat m, double x);
void matRand(Mat a, double min, double max);
void matSig(Mat m);
void matCopy(Mat dst, Mat src);
Mat matSlice(Mat m, size_t n, size_t i); // n rows starting at row i
void shuffleRows(Mat m);
Mat combineCols(Mat a, Mat b);
size_t matArgmax(Mat row);

typedef struct {
  size_t l;     // number of weight layers (= number of layer sizes - 1)
  Mat *weights;
  Mat *biases;
  Mat *acts;
}nNet;
nNet nnAlloc(size_t *layers, size_t l);
void nnFree(nNet nn);
void nnPrint(nNet n);
void nnRand(nNet n);
void nnForward(nNet n);
// Reference (slow, simple) backprop. Fills ng with the mean gradient of nnCost.
void nnBackprop(nNet nn, nNet ng, Mat in, Mat out);
// BLAS backprop. Fills ng with the mean gradient of nnCost and returns the cost.
double nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out);
// Mini-batch step over `data` = [inputs | outputs] (one sample per row).
// Reshuffles `data` at the start of every epoch. Returns the batch cost.
double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter);
void nnLearn(nNet nn, nNet ng, double r);
void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter);
void nnNull(nNet nn);
double nnCost(nNet n, Mat in, Mat out);
bool nnSave(nNet nn, FILE *out);
bool nnLoad(FILE *in, nNet *out);

double sig(double a);
void getT(double *ss);

void matProd_t(Mat dest, Mat a, Mat b); // dest = a*b (BLAS)
void matSum_t(Mat dest, Mat a);
void scaleRow(Mat m, size_t row, double alpha);

#endif // !NN

#if defined(nn_core) && !defined(NN_IMPLEMENTATION)
#define NN_IMPLEMENTATION

#define NN_MAGIC "nn.h.mat"
#define NN_MAX_LAYERS 1024
#define NN_MAX_WIDTH (1u << 20)

void getT(double *ss){
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  *ss = ts.tv_sec + ts.tv_nsec/1000000000.0;
}

double sig(double a){
  return 1/(1+exp(-a));
}

void matSig(Mat m){
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) {
      mat_at(m, i, j) = sig(mat_at(m, i, j));
    }
  }
}

void printMat(Mat m){
  for (size_t i=0;i<m.rows;i++) {
    for (size_t j=0;j<m.cols;j++) {
      printf("%f, ", mat_at(m, i, j));
    }
    printf("\n");
  }
}

void matRand(Mat a, double min, double max){
  for (size_t i = 0; i < a.rows; i++) {
    for (size_t j = 0; j < a.cols; j++) {
      mat_at(a, i, j) = min + ((double)rand()/RAND_MAX)*(max-min);
    }
  }
}

Mat matAlloc(size_t rows, size_t cols){
  assert(rows > 0);
  assert(cols > 0);
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.s = calloc(rows*cols ,sizeof(double));
  assert(m.s != NULL);
  return m;
}

void matFree(Mat m){
  free(m.s);
}

void matSum(Mat dest, Mat a){
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (size_t i=0;i<a.rows;i++) {
    for (size_t j=0;j<a.cols;j++) {
      mat_at(dest, i,j) += mat_at(a, i,j);
    }
  }
}

void matSum_t(Mat dest, Mat a){
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (size_t i = 0; i < a.rows; i++) {
    cblas_daxpy(a.cols, 1.0, &mat_at(a, i, 0), 1, &mat_at(dest, i, 0), 1);
  }
}

void matProd(Mat dest, Mat a, Mat b){
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  for (size_t i=0;i<dest.rows;i++) {
    for (size_t j=0;j<dest.cols;j++) {
      double acc = 0;
      for (size_t k = 0; k < a.cols; k++) {
        acc += mat_at(a, i, k)*mat_at(b, k, j);
      }
      mat_at(dest, i, j) = acc;
    }
  }
}

void matProd_t(Mat dest, Mat a, Mat b){
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              a.rows, b.cols, a.cols, 1.0, a.s, a.stride,
              b.s, b.stride, 0.0, dest.s, dest.stride);
}

void scaleRow(Mat m, size_t row, double alpha) {
  assert(row < m.rows);
  cblas_dscal(m.cols, alpha, &mat_at(m, row, 0), 1);
}

void matFill(Mat m, double x){
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) {
      mat_at(m, i, j) = x;
    }
  }
}

void matCopy(Mat dst, Mat src){
  assert(src.cols == dst.cols);
  assert(src.rows == dst.rows);
  if (src.stride == src.cols && dst.stride == dst.cols) {
    memcpy(dst.s, src.s, dst.rows*dst.cols*sizeof(double));
    return;
  }
  for (size_t i = 0; i < src.rows; i++) {
    memcpy(&mat_at(dst, i, 0), &mat_at(src, i, 0), src.cols*sizeof(double));
  }
}

Mat matRow(Mat m, size_t i){
  assert(i < m.rows);
  return (Mat){.rows = 1,
               .cols = m.cols,
               .stride = m.stride,
               .s = &mat_at(m, i, 0)};
}

Mat matSlice(Mat m, size_t n, size_t i){
  assert(n > 0);
  assert(i + n <= m.rows);
  return (Mat){.rows = n,
               .cols = m.cols,
               .stride = m.stride,
               .s = m.s+(i*m.stride)};
}

void shuffleRows(Mat m){
  if (m.rows < 2) return;
  double *temp = malloc(sizeof(double)*m.cols);
  assert(temp != NULL);
  for (size_t i = m.rows - 1; i > 0; i--) {
    size_t j = (size_t)rand() % (i + 1);
    if (i == j) continue;
    memcpy(temp, &mat_at(m, i, 0), m.cols*sizeof(double));
    memcpy(&mat_at(m, i, 0), &mat_at(m, j, 0), m.cols*sizeof(double));
    memcpy(&mat_at(m, j, 0), temp, m.cols*sizeof(double));
  }
  free(temp);
}

Mat combineCols(Mat a, Mat b){
  assert(a.rows == b.rows);
  Mat c = matAlloc(a.rows, a.cols + b.cols);
  for (size_t i = 0; i < a.rows; i++) {
    memcpy(&mat_at(c, i, 0), &mat_at(a, i, 0), sizeof(double)*a.cols);
    memcpy(&mat_at(c, i, a.cols), &mat_at(b, i, 0), sizeof(double)*b.cols);
  }
  return c;
}

size_t matArgmax(Mat row){
  assert(row.rows == 1);
  assert(row.cols > 0);
  size_t best = 0;
  for (size_t j = 1; j < row.cols; j++) {
    if (mat_at(row, 0, j) > mat_at(row, 0, best)) best = j;
  }
  return best;
}

nNet nnAlloc(size_t *layers, size_t l){
  assert(l >= 2);
  nNet r_nn;
  r_nn.l = l - 1;
  r_nn.weights = malloc(sizeof(*r_nn.weights)*(r_nn.l));
  r_nn.biases = malloc(sizeof(*r_nn.biases)*(r_nn.l));
  r_nn.acts = malloc(sizeof(*r_nn.acts)*(r_nn.l+1));
  assert(r_nn.weights && r_nn.biases && r_nn.acts);

  r_nn.acts[0] = matAlloc(1, layers[0]);
  for (size_t i = 1; i < l; i++) {
    r_nn.weights[i-1] = matAlloc(r_nn.acts[i-1].cols, layers[i]);
    r_nn.biases[i-1] = matAlloc(1, layers[i]);
    r_nn.acts[i] = matAlloc(1, layers[i]);
  }
  return r_nn;
}

void nnFree(nNet nn){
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

// Xavier/Glorot uniform init for weights, zero biases.
void nnRand(nNet n){
  for (size_t i = 0; i < n.l; i++) {
    double lim = sqrt(6.0/(n.weights[i].rows + n.weights[i].cols));
    matRand(n.weights[i], -lim, lim);
    matFill(n.biases[i], 0);
  }
}

void nnPrint(nNet n){
  for (size_t i = 0; i < n.l; i++) {
    printf("weights %zu \n", i);
    printMat(n.weights[i]);

    printf("biases %zu \n", i);
    printMat(n.biases[i]);
  }
}

void nnNull(nNet nn){
  for (size_t i = 0; i < nn.l; i++) {
    matFill(nn.weights[i], 0);
    matFill(nn.biases[i], 0);
    matFill(nn.acts[i], 0);
  }
  matFill(nn.acts[nn.l], 0);
}

void nnForward(nNet n){
  for (size_t i = 0; i < n.l; i++) {
    matProd_t(n.acts[i+1], n.acts[i], n.weights[i]);
    matSum_t(n.acts[i+1], n.biases[i]);
    matSig(n.acts[i+1]);
  }
}

double nnCost(nNet n, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(in.rows > 0);
  assert(in.cols == nnInput(n).cols);
  assert(out.cols == nnOutput(n).cols);

  double c = 0;
  size_t l = in.rows;
  for (size_t i = 0; i < l; i++) {
    matCopy(nnInput(n), matRow(in, i));
    nnForward(n);
    for (size_t j = 0; j < out.cols; j++) {
      double d = mat_at(nnOutput(n), 0, j) - mat_at(out, i, j);
      c += d*d;
    }
  }
  return c/l;
}

double nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(in.rows > 0);
  assert(nnInput(nn).cols == in.cols);
  assert(nnOutput(nn).cols == out.cols);
  size_t n = in.rows;

  size_t maxw = 0;
  for (size_t l = 0; l <= nn.l; l++) {
    if (nn.acts[l].cols > maxw) maxw = nn.acts[l].cols;
  }
  // delta = dC/dz for the current layer, prev = same for the layer below
  double *delta = malloc(maxw*sizeof(double));
  double *prev = malloc(maxw*sizeof(double));
  assert(delta && prev);

  nnNull(ng);
  double cost = 0;
  for (size_t i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);

    Mat a = nnOutput(nn);
    for (size_t j = 0; j < a.cols; j++) {
      double av = mat_at(a, 0, j);
      double d = av - mat_at(out, i, j);
      cost += d*d;
      delta[j] = 2*d*av*(1 - av);
    }

    for (size_t l = nn.l; l > 0; l--) {
      Mat ap = nn.acts[l-1];
      Mat w = nn.weights[l-1];
      size_t nl = nn.acts[l].cols;

      // dB += delta ; dW += a_prev^T * delta
      cblas_daxpy(nl, 1.0, delta, 1, ng.biases[l-1].s, 1);
      cblas_dger(CblasRowMajor, ap.cols, nl, 1.0, ap.s, 1, delta, 1,
                 ng.weights[l-1].s, ng.weights[l-1].stride);

      if (l > 1) {
        // prev = (W * delta) .* a_prev(1 - a_prev)
        cblas_dgemv(CblasRowMajor, CblasNoTrans, w.rows, w.cols, 1.0,
                    w.s, w.stride, delta, 1, 0.0, prev, 1);
        for (size_t j = 0; j < ap.cols; j++) {
          double av = mat_at(ap, 0, j);
          prev[j] *= av*(1 - av);
        }
        double *t = delta; delta = prev; prev = t;
      }
    }
  }

  double alpha = 1.0 / n;
  for (size_t i = 0; i < ng.l; i++) {
    cblas_dscal(ng.weights[i].rows*ng.weights[i].cols, alpha, ng.weights[i].s, 1);
    cblas_dscal(ng.biases[i].rows*ng.biases[i].cols, alpha, ng.biases[i].s, 1);
  }
  free(delta);
  free(prev);
  return cost/n;
}

void nnBackprop(nNet nn, nNet ng, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(in.rows > 0);
  assert(nnInput(nn).cols == in.cols);
  assert(nnOutput(nn).cols == out.cols);
  size_t n = in.rows;
  nnNull(ng);
  for (size_t i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);
    for (size_t j = 0; j < nn.l; j++) {
      matFill(ng.acts[j], 0);
    }
    // ng.acts[l] holds dC/da for layer l
    for (size_t j = 0; j < out.cols; j++) {
      mat_at(nnOutput(ng), 0, j) = 2*(mat_at(nnOutput(nn), 0, j) - mat_at(out, i, j));
    }
    for (size_t l = nn.l; l > 0; l--) {
      for (size_t j = 0; j < nn.acts[l].cols; j++) {
        double a = mat_at(nn.acts[l], 0, j);
        double dz = mat_at(ng.acts[l], 0, j)*a*(1-a);
        mat_at(ng.biases[l-1], 0, j) += dz;
        for (size_t k = 0; k < nn.acts[l-1].cols; k++) {
          double pa = mat_at(nn.acts[l-1], 0, k);
          double w = mat_at(nn.weights[l-1], k, j);
          mat_at(ng.weights[l-1], k, j) += dz*pa;
          mat_at(ng.acts[l-1], 0, k) += dz*w;
        }
      }
    }
  }
  double alpha = 1.0 / n;
  for (size_t i = 0; i < ng.l; i++) {
    cblas_dscal(ng.weights[i].rows*ng.weights[i].cols, alpha, ng.weights[i].s, 1);
    cblas_dscal(ng.biases[i].rows*ng.biases[i].cols, alpha, ng.biases[i].s, 1);
  }
}

double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter){
  size_t in_cols = nnInput(nn).cols;
  size_t out_cols = nnOutput(nn).cols;
  assert(data.cols == in_cols + out_cols);
  assert(batch > 0 && batch <= data.rows);

  // Leftover rows (data.rows % batch) are skipped for one epoch and come
  // back in after the next shuffle.
  size_t per_epoch = data.rows / batch;
  size_t b = iter % per_epoch;
  if (b == 0) shuffleRows(data);

  Mat s = matSlice(data, batch, b*batch);
  Mat s_in = {.rows = batch, .cols = in_cols, .stride = s.stride, .s = s.s};
  Mat s_out = {.rows = batch, .cols = out_cols, .stride = s.stride, .s = s.s + in_cols};
  return nnOptimisedBackprop(nn, ng, s_in, s_out);
}

void nnLearn(nNet nn, nNet ng, double r){
  for (size_t i = 0; i < nn.l; i++) {
    for (size_t j = 0; j < nn.weights[i].rows; j++) {
      for (size_t k = 0; k < nn.weights[i].cols; k++) {
        mat_at(nn.weights[i], j, k) -= r*mat_at(ng.weights[i], j, k);
      }
    }
    for (size_t j = 0; j < nn.biases[i].rows; j++) {
      for (size_t k = 0; k < nn.biases[i].cols; k++) {
        mat_at(nn.biases[i], j, k) -= r*mat_at(ng.biases[i], j, k);
      }
    }
  }
}

static void nn__adamMat(Mat p, Mat g, Mat v, Mat m, double b1, double b2,
                        double r, double eps, double c1, double c2){
  for (size_t j = 0; j < p.rows; j++) {
    for (size_t k = 0; k < p.cols; k++) {
      double gr = mat_at(g, j, k);
      double vv = b2*mat_at(v, j, k) + (1-b2)*gr*gr;
      double mm = b1*mat_at(m, j, k) + (1-b1)*gr;
      mat_at(v, j, k) = vv;
      mat_at(m, j, k) = mm;
      mat_at(p, j, k) -= r*(mm/c1)/(eps + sqrt(vv/c2));
    }
  }
}

void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter){
  // bias corrections, computed once per step instead of per parameter
  double c1 = 1 - pow(b1, iter+1);
  double c2 = 1 - pow(b2, iter+1);
  for (size_t i = 0; i < nn.l; i++) {
    nn__adamMat(nn.weights[i], ng.weights[i], v.weights[i], m.weights[i], b1, b2, r, eps, c1, c2);
    nn__adamMat(nn.biases[i], ng.biases[i], v.biases[i], m.biases[i], b1, b2, r, eps, c1, c2);
  }
}

static bool nn__writeMat(Mat m, FILE *out){
  for (size_t i = 0; i < m.rows; i++) {
    if (fwrite(&mat_at(m, i, 0), sizeof(double), m.cols, out) != m.cols) return false;
  }
  return true;
}

static bool nn__readMat(Mat m, FILE *in){
  for (size_t i = 0; i < m.rows; i++) {
    if (fread(&mat_at(m, i, 0), sizeof(double), m.cols, in) != m.cols) return false;
  }
  return true;
}

// File format: "nn.h.mat" | size_t l | size_t arch[l] | weights... | biases...
bool nnSave(nNet nn, FILE *out){
  if (!out) return false;
  size_t l = nn.l + 1;
  if (fwrite(NN_MAGIC, 1, 8, out) != 8) return false;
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

bool nnLoad(FILE *in, nNet *out){
  if (!in || !out) return false;

  char magic[8];
  if (fread(magic, 1, 8, in) != 8 || memcmp(magic, NN_MAGIC, 8) != 0) return false;

  size_t l;
  if (fread(&l, sizeof(l), 1, in) != 1) return false;
  if (l < 2 || l > NN_MAX_LAYERS) return false;

  size_t *arch = malloc(l*sizeof(*arch));
  if (!arch) return false;
  bool ok = fread(arch, sizeof(*arch), l, in) == l;
  for (size_t i = 0; ok && i < l; i++) {
    if (arch[i] == 0 || arch[i] > NN_MAX_WIDTH) ok = false;
  }
  if (!ok) {
    free(arch);
    return false;
  }

  nNet nn = nnAlloc(arch, l);
  free(arch);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMat(nn.weights[i], in);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMat(nn.biases[i], in);
  if (!ok) {
    nnFree(nn);
    return false;
  }
  *out = nn;
  return true;
}

#endif // nn_core
