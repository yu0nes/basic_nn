# basic_nn (`nn.h`)

A fast, single-header C neural network library (`nn.h`) featuring AVX2+FMA fused kernels, a persistent physical-core `pthread` thread pool, OpenBLAS GEMM, and bundled MNIST training/testing tools plus an interactive Raylib digit-drawing GUI.

## Highlights

- **Single-header stb-style API**: `#define nn_core` and `#include "nn.h"`.
- **Precision toggle**: Defaults to `float32` (`nn_real`) for 2× SIMD width and bandwidth, with a compile-time `-DNN_DOUBLE` fallback for full FP64 precision.
- **Two-regime adaptive multithreading**: Persistent C11-atomic spin-then-park `pthread` pool pinned to physical CPU cores (`openblas_set_num_threads(1)` globally to prevent thread oversubscription). Automatically switches between:
  - **Regime 1 (data-parallel)**: L2-resident cache-tiled micro-batches with zero-copy inputs and AVX2 gradient reduction.
  - **Regime 2 (intra-op slab-parallel)**: Layer-by-layer slab-parallel GEMM writing `dW` directly into `ng.weights[l]` with `alpha = 1/B, beta = 0`.
- **AVX2 + FMA fused kernels**: Vectorized Cody-Waite + degree-6 Horner `expf`/sigmoid (`5.96e-08` max error vs `libm`), fused bias+activation, fused loss+delta+`dB`, fused hidden `act'`+`dB`, and 2×-unrolled algebraically simplified parallel Adam & SGD.
- **Modern building blocks**: Sigmoid and ReLU activations, MSE and numerically stable Softmax+Cross-Entropy losses, He/Xavier initialization, `xoshiro256**` PRNG, and O(N) index-permuted stochastic mini-batching with parallel gather.
- **Versioned serialization**: `nnSave` writes v2 (`"nn.h.m2\0"`) storing dtype, activation, and loss metadata; `nnLoad` also reads legacy v1 (`"nn.h.mat"`) FP64 models with automatic `float` ↔ `double` conversion.
- **Complete tooling**: MNIST trainer (`mnist_trainer.c`), CLI tester (`mnist_tester.c`), interactive Raylib drawing GUI (`gui.c`), ASan/UBSan test suite (`tests/test_nn.c`), and a C vs PyTorch benchmark suite (`bench/`).

---

## Benchmarks (`nn.h` vs PyTorch 2.16.0+cpu)

Measured on an **AMD Ryzen 7 5825U** (8 physical Zen 3 cores, AVX2 + FMA, GCC 13.3).
- **`nn.h`**: 1-thread OpenBLAS (Zen 3) + persistent 8-core `pthread` pool + AVX2+FMA fused kernels (FP32, 8 threads).
- **PyTorch**: `2.16.0+cpu` with **Intel MKL 2026.2 + oneDNN v3.14.1** (FP32, 8 threads).

| Workload | `nn.h` (8T FP32) | PyTorch 2.16 (8T FP32) | Speedup |
|---|---:|---:|---:|
| **W1** `[784,64,64,10]` Sig+MSE `B=3000` | **3.261 ms** (`303.1 GFLOPS`) | 4.746 ms (`208.3 GFLOPS`) | **1.46× faster** |
| **W1** `[784,64,64,10]` Sig+MSE `B=256` | **0.372 ms** (`227.0 GFLOPS`) | 0.893 ms (`94.5 GFLOPS`) | **2.40× faster** |
| **W2** `[784,256,256,10]` ReLU+CE `B=256` | 2.291 ms (`180.2 GFLOPS`) | **1.818 ms** (`227.1 GFLOPS`) | 0.79× |
| **W2** `[784,256,256,10]` ReLU+CE `B=1024` | **4.653 ms** (`354.9 GFLOPS`)* | 5.842 ms (`282.7 GFLOPS`) | **1.26× faster** |
| **W3** `[784,512,512,256,10]` ReLU+CE `B=256` | **3.888 ms** (`315.0 GFLOPS`) | 5.027 ms (`243.6 GFLOPS`) | **1.29× faster** |
| **W3** `[784,512,512,256,10]` ReLU+CE `B=1024` | **11.652 ms** (`420.3 GFLOPS`) | 16.125 ms (`303.7 GFLOPS`) | **1.38× faster** |
| **W4** `[1024,1024,1024,1024]` ReLU+CE `B=64` | **11.086 ms** (`109.0 GFLOPS`) | 14.389 ms (`84.0 GFLOPS`) | **1.30× faster** |
| **W4** `[1024,1024,1024,1024]` ReLU+CE `B=512` | **28.230 ms** (`342.3 GFLOPS`) | 35.198 ms (`274.6 GFLOPS`) | **1.25× faster** |
| **Inference W1** (`N=10000`) | **3.617 ms** (`2.76M samp/s`) | 7.758 ms (`1.29M samp/s`) | **2.15× faster** |
| **Inference W2** (`N=10000`) | **15.011 ms** (`666k samp/s`) | 23.249 ms (`430k samp/s`) | **1.55× faster** |

*\*From the `[T=8]` thread-scaling sweep; initial sweep row measured `5.643 ms` (`292.7 GFLOPS`).*

### Thread Scaling (`nn.h`, FP32)

| Threads | W2 `B=1024` | Speedup | W4 `B=512` | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 12.132 ms (`136.1 GFLOPS`) | 1.00× | 96.904 ms (`99.7 GFLOPS`) | 1.00× |
| 2 | 7.285 ms (`226.7 GFLOPS`) | 1.67× | 51.982 ms (`185.9 GFLOPS`) | 1.86× |
| 4 | 5.631 ms (`293.3 GFLOPS`) | 2.15× | 36.411 ms (`265.4 GFLOPS`) | 2.66× |
| 8 | 4.653 ms (`354.9 GFLOPS`) | 2.61× | 29.777 ms (`324.5 GFLOPS`) | 3.25× |

### End-to-End MNIST

- `500` iterations, batch `3000`, `[784, 64, 64, 10]` (Sigmoid + MSE), 8 threads:
  - Training time: **`1.908s`** (`0.0038s/iter`, **`786,074 samples/sec`**)
  - Train accuracy: **`97.86%`**
  - Test accuracy: **`96.24%`** (`10,000` images)

---

## Requirements

- GCC or Clang (tested with GCC 13.3 on Linux x86_64)
- `libopenblas-dev` (`cblas.h` and `-lopenblas`)
- `libm` and `pthread`
- Raylib (`./include` and `./lib/libraylib.a`) for building `gui`
- Optional: Python 3 + PyTorch (e.g. in `.venv/`) to run `bench/bench_pytorch.py`

## Quick Start

```bash
# Build mnist_trainer, mnist_tester, and gui
make

# Run ASan + UBSan unit tests (FP32 default and FP64 fallback)
make test
make test-double

# Run the C benchmark suite
make bench

# Run the matching PyTorch benchmark (requires PyTorch in .venv)
.venv/bin/python bench/bench_pytorch.py

# Train and evaluate on MNIST
./mnist_trainer
./mnist_tester

# Launch the interactive Raylib drawing GUI
./gui
```

## Minimal Usage Example

```c
#define nn_core
#include "nn.h"

int main(void) {
  nnSeed(42);
  size_t arch[] = {784, 256, 256, 10};
  size_t l = sizeof(arch) / sizeof(arch[0]);

  nNet nn = nnAllocEx(arch, l, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
  nNet ng = nnAllocEx(arch, l, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
  nNet v  = nnAllocEx(arch, l, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
  nNet m  = nnAllocEx(arch, l, NN_ACT_RELU, NN_LOSS_SOFTMAX_CE);
  nnRand(nn);
  nnNull(v);
  nnNull(m);

  Mat x = matAlloc(256, 784);
  Mat y = matAlloc(256, 10);
  // ... fill x and one-hot y ...

  double cost = nnOptimisedBackprop(nn, ng, x, y);
  nnAdamLearn(nn, ng, v, m, 0.9, 0.999, 1e-3, 1e-8, 0);

  Mat preds = matAlloc(256, 10);
  nnForwardBatch(nn, x, preds);

  matFree(x); matFree(y); matFree(preds);
  nnFree(nn); nnFree(ng); nnFree(v); nnFree(m);
  return 0;
}
```

Compile with:
```bash
gcc -march=native -O3 -fno-math-errno -fno-trapping-math -pthread main.c -lopenblas -lm -pthread
```
Add `-DNN_DOUBLE` to switch `nn_real` from `float` to `double`.

## Project Structure

| File | Description |
|---|---|
| `nn.h` | Single-header neural network library (matrices, thread pool, AVX2+FMA kernels, backprop, Adam/SGD, serialization) |
| `mnist.h` | IDX MNIST dataset loader and batched evaluation helpers |
| `mnist_trainer.c` | Trains a `[784, 64, 64, 10]` network on MNIST and saves `mnistnn` |
| `mnist_tester.c` | Loads `mnistnn`, reports test accuracy, and inspects individual predictions |
| `gui.c` | Interactive Raylib canvas for drawing digits and running live predictions |
| `tests/test_nn.c` | ASan/UBSan unit tests (gradients, parallel regimes, AVX2 sigmoid, Adam, save/load v1 & v2) |
| `bench/bench_nn.c` | C throughput, GFLOPS, and thread-scaling benchmark suite |
| `bench/bench_pytorch.py` | Matching PyTorch benchmark script |
| `Makefile` | Build, test, and benchmark targets |

## Origin, Inspiration & AI Assistance

This project started heavily inspired by [Tsoding's neural networks in C series](https://www.youtube.com/playlist?list=PLpM-Dvs8t0VZPZKggcql-MmjaBdZKeDMw) and its single-header `nn.h` style. The core library, matrix/network primitives, backpropagation, Adam optimizer, serialization, and MNIST tooling were built manually first.

After building the main parts of the library manually, AI assistance was also used for various parts of the repository — including bug fixes, test and GUI improvements, the AVX2+FMA and multithreading performance overhaul, the benchmark harness, and documentation.

## License

This project is licensed under the [MIT License](LICENSE).
