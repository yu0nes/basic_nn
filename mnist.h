#ifndef MNIST_H
#define MNIST_H
// Shared MNIST (IDX format) loading. Include after `#define nn_core` + nn.h.
#include "nn.h"

typedef struct {
  // One allocation holding every sample as a row: [rows*cols pixels | 10 one-hot]
  Mat data;
  Mat images; // view into data: n x rows*cols, values in [0, 1]
  Mat labels; // view into data: n x 10, one-hot
  int rows, cols;
} MnistSet;

static bool mnist__readU32(FILE *f, uint32_t *v){
  unsigned char b[4];
  if (fread(b, 1, 4, f) != 4) return false;
  *v = ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
  return true;
}

// Returns false (after printing the reason to stderr) on any error.
static bool mnistLoad(const char *images_path, const char *labels_path, MnistSet *out){
  bool ok = false;
  uint8_t *raw_img = NULL, *raw_lbl = NULL;
  FILE *fi = fopen(images_path, "rb");
  FILE *fl = fopen(labels_path, "rb");
  if (!fi) { perror(images_path); goto done; }
  if (!fl) { perror(labels_path); goto done; }

  uint32_t magic, n, rows, cols, nl;
  if (!mnist__readU32(fi, &magic) || magic != 0x00000803 ||
      !mnist__readU32(fi, &n) || !mnist__readU32(fi, &rows) || !mnist__readU32(fi, &cols)) {
    fprintf(stderr, "%s: not a valid IDX image file\n", images_path);
    goto done;
  }
  if (!mnist__readU32(fl, &magic) || magic != 0x00000801 || !mnist__readU32(fl, &nl)) {
    fprintf(stderr, "%s: not a valid IDX label file\n", labels_path);
    goto done;
  }
  if (n == 0 || rows == 0 || cols == 0 || rows > 1024 || cols > 1024) {
    fprintf(stderr, "%s: bad dimensions %ux%ux%u\n", images_path, n, rows, cols);
    goto done;
  }
  if (n != nl) {
    fprintf(stderr, "image count (%u) and label count (%u) differ\n", n, nl);
    goto done;
  }

  size_t px = (size_t)rows*cols;
  raw_img = malloc((size_t)n*px);
  raw_lbl = malloc(n);
  if (!raw_img || !raw_lbl) { perror("malloc"); goto done; }
  if (fread(raw_img, 1, (size_t)n*px, fi) != (size_t)n*px) {
    fprintf(stderr, "%s: file is truncated\n", images_path);
    goto done;
  }
  if (fread(raw_lbl, 1, n, fl) != n) {
    fprintf(stderr, "%s: file is truncated\n", labels_path);
    goto done;
  }
  for (uint32_t i = 0; i < n; i++) {
    if (raw_lbl[i] > 9) {
      fprintf(stderr, "%s: label %u at index %u is out of range\n", labels_path, raw_lbl[i], i);
      goto done;
    }
  }

  out->rows = rows;
  out->cols = cols;
  out->data = matAlloc(n, px + 10); // zero-initialised
  out->images = (Mat){.rows = n, .cols = px, .stride = out->data.stride, .s = out->data.s};
  out->labels = (Mat){.rows = n, .cols = 10, .stride = out->data.stride, .s = out->data.s + px};
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < px; j++) {
      mat_at(out->images, i, j) = (nn_real)(raw_img[i*px + j]/255.0);
    }
    mat_at(out->labels, i, raw_lbl[i]) = NN_REAL_C(1.0);
  }
  ok = true;

done:
  free(raw_img);
  free(raw_lbl);
  if (fi) fclose(fi);
  if (fl) fclose(fl);
  return ok;
}

static void mnistFree(MnistSet *s){
  matFree(s->data);
  s->data.s = s->images.s = s->labels.s = NULL;
}

static void mnistPrintImage(Mat img, int rows, int cols){
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      putchar(mat_at(img, 0, i*cols + j) > 0.5 ? '#' : '.');
    }
    putchar('\n');
  }
}

// Classifies one image and returns the predicted digit; *confidence gets its output.
static size_t mnistPredict(nNet nn, Mat img, double *confidence){
  matCopy(nnInput(nn), img);
  nnForward(nn);
  size_t p = matArgmax(nnOutput(nn));
  if (confidence) *confidence = mat_at(nnOutput(nn), 0, p);
  return p;
}

// Fraction of rows whose predicted class matches the one-hot label (batched).
static double mnistAccuracy(nNet nn, Mat images, Mat labels){
  assert(images.rows == labels.rows && images.rows > 0);
  size_t n = images.rows;
  size_t chunk = n < 1024 ? n : 1024;
  Mat preds = matAlloc(chunk, labels.cols);
  size_t correct = 0;
  for (size_t off = 0; off < n; off += chunk) {
    size_t m = n - off < chunk ? n - off : chunk;
    Mat in_c = matSlice(images, m, off);
    Mat out_c = matSlice(preds, m, 0);
    nnForwardBatch(nn, in_c, out_c);
    for (size_t i = 0; i < m; i++) {
      if (matArgmax(matRow(out_c, i)) == matArgmax(matRow(labels, off + i))) correct++;
    }
  }
  matFree(preds);
  return (double)correct/n;
}

#endif // MNIST_H
