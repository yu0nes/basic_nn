#define nn_core
#include "../nn.h"

static double mlp_flops_per_sample(const size_t *arch, size_t l) {
  double macs = 0.0;
  for (size_t i = 0; i + 1 < l; i++) macs += (double)arch[i] * (double)arch[i + 1];
  // Forward GEMM (2*MACs) + Backward dW (2*MACs) + Backward dZ (2*MACs) = 6 * MACs
  return 6.0 * macs;
}

static void bench_train(const char *name, size_t *arch, size_t l,
                        nnAct act, nnLoss loss, size_t batch, int warmup, int iters) {
  nNet nn = nnAllocEx(arch, l, act, loss);
  nNet ng = nnAllocEx(arch, l, act, loss);
  nNet v  = nnAllocEx(arch, l, act, loss);
  nNet m  = nnAllocEx(arch, l, act, loss);
  nnRand(nn);
  nnNull(v);
  nnNull(m);

  Mat in = matAlloc(batch, arch[0]);
  Mat out = matAlloc(batch, arch[l - 1]);
  matRand(in, NN_REAL_C(0.0), NN_REAL_C(1.0));
  for (size_t i = 0; i < batch; i++) mat_at(out, i, i % arch[l - 1]) = NN_REAL_C(1.0);

  for (int i = 0; i < warmup; i++) {
    nnOptimisedBackprop(nn, ng, in, out);
    nnAdamLearn(nn, ng, v, m, 0.85, 0.99, 0.001, 1e-8, i);
  }

  double t0, t1;
  getT(&t0);
  for (int i = 0; i < iters; i++) {
    nnOptimisedBackprop(nn, ng, in, out);
    nnAdamLearn(nn, ng, v, m, 0.85, 0.99, 0.001, 1e-8, warmup + i);
  }
  getT(&t1);

  double dt = t1 - t0;
  double ms = (dt / iters) * 1000.0;
  double sps = (double)batch * (double)iters / dt;
  double gflops = mlp_flops_per_sample(arch, l) * sps / 1e9;
  printf("  %-34s B=%4zu  %7.3f ms/iter  %10.0f samp/s  %6.1f GFLOPS\n",
         name, batch, ms, sps, gflops);

  matFree(in); matFree(out);
  nnFree(nn); nnFree(ng); nnFree(v); nnFree(m);
}

static void bench_infer(const char *name, size_t *arch, size_t l,
                        nnAct act, nnLoss loss, size_t n, int iters) {
  nNet nn = nnAllocEx(arch, l, act, loss);
  nnRand(nn);
  Mat in = matAlloc(n, arch[0]);
  Mat out = matAlloc(n, arch[l - 1]);
  matRand(in, NN_REAL_C(0.0), NN_REAL_C(1.0));
  nnForwardBatch(nn, in, out);

  double t0, t1;
  getT(&t0);
  for (int i = 0; i < iters; i++) nnForwardBatch(nn, in, out);
  getT(&t1);
  double dt = t1 - t0;
  double ms = (dt / iters) * 1000.0;
  double sps = (double)n * (double)iters / dt;
  printf("  %-34s N=%5zu %7.3f ms/pass  %10.0f samp/s\n", name, n, ms, sps);
  matFree(in); matFree(out); nnFree(nn);
}

int main(int argc, char **argv) {
  int threads = 0;
  for (int i = 1; i + 1 < argc; i++) {
    if (strcmp(argv[i], "--threads") == 0) threads = atoi(argv[i + 1]);
  }
  nnSetNumThreads(threads);
  nnSeed(1234);

  printf("=== nn.h Benchmark (%s, %d threads) ===\n",
#ifdef NN_DOUBLE
         "FP64",
#else
         "FP32",
#endif
         nnGetNumThreads());

  size_t w1[] = {784, 64, 64, 10};
  size_t w2[] = {784, 256, 256, 10};
  size_t w3[] = {784, 512, 512, 256, 10};
  size_t w4[] = {1024, 1024, 1024, 1024};

  printf("\nTraining (Forward + Backward + Adam):\n");
  bench_train("W1 [784,64,64,10] Sig+MSE",         w1, 4, NN_ACT_SIGMOID, NN_LOSS_MSE,        3000, 10, 100);
  bench_train("W1 [784,64,64,10] Sig+MSE",         w1, 4, NN_ACT_SIGMOID, NN_LOSS_MSE,         256, 20, 400);
  bench_train("W2 [784,256,256,10] ReLU+CE",       w2, 4, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE,  256, 10, 200);
  bench_train("W2 [784,256,256,10] ReLU+CE",       w2, 4, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE, 1024, 10,  80);
  bench_train("W3 [784,512,512,256,10] ReLU+CE",   w3, 5, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE,  256, 10, 100);
  bench_train("W3 [784,512,512,256,10] ReLU+CE",   w3, 5, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE, 1024,  5,  40);
  bench_train("W4 [1024,1024,1024,1024] ReLU+CE", w4, 4, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE,   64,  5,  40);
  bench_train("W4 [1024,1024,1024,1024] ReLU+CE", w4, 4, NN_ACT_RELU,    NN_LOSS_SOFTMAX_CE,  512,  3,  15);

  printf("\nInference (nnForwardBatch):\n");
  bench_infer("W1 [784,64,64,10] Sig",  w1, 4, NN_ACT_SIGMOID, NN_LOSS_MSE,        10000, 30);
  bench_infer("W2 [784,256,256,10] ReLU", w2, 4, NN_ACT_RELU,  NN_LOSS_SOFTMAX_CE, 10000, 15);

  if (threads == 0) {
    printf("\nThread Scaling (W2 B=1024 and W4 B=512):\n");
    int ts[] = {1, 2, 4, 8};
    for (int i = 0; i < 4; i++) {
      nnSetNumThreads(ts[i]);
      printf(" [T=%d]\n", ts[i]);
      bench_train("W2 [784,256,256,10] ReLU+CE",       w2, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE, 1024, 5, 40);
      bench_train("W4 [1024,1024,1024,1024] ReLU+CE", w4, 4, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE,  512, 3, 12);
    }
  }
  return 0;
}
