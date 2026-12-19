#define nn_core
#include "nn.h"
#include "mnist.h"

#define MODEL_PATH "mnistnn"

int main(void) {
  // nn.h does many tiny per-sample BLAS calls; OpenBLAS threading only adds overhead
  openblas_set_num_threads(1);
  MnistSet test = {0};
  if (!mnistLoad("./mnist/testdata/images.idx3-ubyte", "./mnist/testdata/labels.idx1-ubyte", &test)) {
    return EXIT_FAILURE;
  }
  size_t n = test.data.rows;
  printf("Loaded %zu test images\n", n);

  FILE *file = fopen(MODEL_PATH, "rb");
  if (!file) {
    perror(MODEL_PATH);
    fprintf(stderr, "Run ./mnist_trainer first to create the model.\n");
    mnistFree(&test);
    return EXIT_FAILURE;
  }
  nNet nn;
  bool loaded = nnLoad(file, &nn);
  fclose(file);
  if (!loaded) {
    fprintf(stderr, "%s: invalid or corrupt model file. Re-run ./mnist_trainer.\n", MODEL_PATH);
    mnistFree(&test);
    return EXIT_FAILURE;
  }
  if (nnInput(nn).cols != test.images.cols || nnOutput(nn).cols != 10) {
    fprintf(stderr, "%s: model shape (%zu -> %zu) does not match MNIST (%zu -> 10)\n",
            MODEL_PATH, nnInput(nn).cols, nnOutput(nn).cols, test.images.cols);
    nnFree(nn);
    mnistFree(&test);
    return EXIT_FAILURE;
  }

  printf("Test accuracy: %.2f%% (%zu images)\n", 100*mnistAccuracy(nn, test.images, test.labels), n);

  for (;;) {
    printf("index between 0 and %zu (-1 to quit): ", n - 1);
    fflush(stdout);
    long idx;
    int r = scanf("%ld", &idx);
    if (r == EOF) break;
    if (r != 1) {
      int c;
      while ((c = getchar()) != '\n' && c != EOF) {}
      printf("not a number\n");
      continue;
    }
    if (idx == -1) break;
    if (idx < 0 || (size_t)idx >= n) {
      printf("index out of range\n");
      continue;
    }

    Mat img = matRow(test.images, idx);
    printf("\nimage no: %ld\n", idx);
    mnistPrintImage(img, test.rows, test.cols);
    double c;
    size_t p = mnistPredict(nn, img, &c);
    printf("expected : %zu, got : %zu, confidence : %.2f%%\n",
           matArgmax(matRow(test.labels, idx)), p, c*100);
  }

  nnFree(nn);
  mnistFree(&test);
  return 0;
}
