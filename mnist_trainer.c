#define nn_core
#include "nn.h"
#include "mnist.h"

#define MODEL_PATH "mnistnn"

// Writes to a temp file first so a failed save never destroys the old model.
static bool save_model(nNet nn, const char *path){
  char tmp[256];
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "wb");
  if (!f) {
    perror(tmp);
    return false;
  }
  bool ok = nnSave(nn, f);
  ok = (fclose(f) == 0) && ok;
  if (ok && rename(tmp, path) != 0) {
    perror("rename");
    ok = false;
  }
  if (!ok) remove(tmp);
  return ok;
}

int main(void) {
  // nn.h does many tiny per-sample BLAS calls; OpenBLAS threading only adds overhead
  openblas_set_num_threads(1);
  MnistSet train = {0};
  if (!mnistLoad("./mnist/train-images.idx3-ubyte", "./mnist/labels.idx1-ubyte", &train)) {
    return EXIT_FAILURE;
  }
  printf("Loaded %zu training images (%dx%d)\n", train.data.rows, train.rows, train.cols);

  srand(time(0));
  size_t arch[] = {(size_t)train.rows*train.cols, 64, 64, 10};
  size_t l = sizeof(arch)/sizeof(arch[0]);
  nNet nn = nnAlloc(arch, l);
  nNet ng = nnAlloc(arch, l);
  nNet v = nnAlloc(arch, l);
  nNet m = nnAlloc(arch, l);
  nnRand(nn);
  nnNull(v);
  nnNull(m);

  size_t batch = 3000;
  int niter = 500;
  double rate = 0.01, b1 = 0.85, b2 = 0.99, eps = 1e-8;
  size_t per_epoch = train.data.rows / batch;

  double t0, t1;
  getT(&t0);
  for (int i = 0; i < niter; i++) {
    // O(N) index permutation + parallel gather (does not mutate train.data)
    double cost = nnStocBackprop(nn, ng, train.data, batch, i);
    nnAdamLearn(nn, ng, v, m, b1, b2, rate, eps, i);
    if (i%10 == 0) {
      printf("iter %4d (epoch %3zu), batch cost: %f\n", i, i/per_epoch, cost);
    }
  }
  getT(&t1);
  double elapsed = t1 - t0;
  printf("Trained %d iters (batch %zu) in %.3fs (%.4fs/iter, %.0f samples/sec, %d threads)\n",
         niter, batch, elapsed, elapsed/niter, (double)niter*batch/elapsed, nnGetNumThreads());
  printf("Train cost: %f, train accuracy: %.2f%%\n",
         nnCost(nn, train.images, train.labels), 100*mnistAccuracy(nn, train.images, train.labels));

  if (save_model(nn, MODEL_PATH)) {
    printf("Saved model to %s\n", MODEL_PATH);
  } else {
    fprintf(stderr, "Failed to save model to %s\n", MODEL_PATH);
  }

  for (size_t i = 0; i < 10; i++) {
    Mat img = matRow(train.images, i);
    printf("number : %zu\n", matArgmax(matRow(train.labels, i)));
    mnistPrintImage(img, train.rows, train.cols);
    printf("prediction : %zu\n", mnistPredict(nn, img, NULL));
  }

  nnFree(nn);
  nnFree(ng);
  nnFree(v);
  nnFree(m);
  mnistFree(&train);
  return 0;
}
