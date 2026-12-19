import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp_flops_per_sample(arch):
    macs = sum(arch[i] * arch[i + 1] for i in range(len(arch) - 1))
    return 6.0 * macs


def make_mlp(arch, act_name, out_act=False):
    layers = []
    for i in range(len(arch) - 1):
        layers.append(nn.Linear(arch[i], arch[i + 1]))
        if i + 1 < len(arch) - 1 or out_act:
            layers.append(nn.Sigmoid() if act_name == "sigmoid" else nn.ReLU())
    return nn.Sequential(*layers)


def bench_train(name, arch, act_name, loss_name, batch, warmup, iters):
    model = make_mlp(arch, act_name, out_act=(loss_name == "mse"))
    opt = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.85, 0.99), eps=1e-8)
    x = torch.rand(batch, arch[0], dtype=torch.float32)
    targets = torch.arange(batch) % arch[-1]
    if loss_name == "mse":
        y = F.one_hot(targets, num_classes=arch[-1]).float()

    def step():
        opt.zero_grad(set_to_none=True)
        out = model(x)
        if loss_name == "mse":
            loss = ((out - y) ** 2).sum(dim=1).mean()
        else:
            loss = F.cross_entropy(out, targets)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()

    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    dt = time.perf_counter() - t0

    ms = (dt / iters) * 1000.0
    sps = batch * iters / dt
    gflops = mlp_flops_per_sample(arch) * sps / 1e9
    print(f"  {name:<34} B={batch:4d}  {ms:7.3f} ms/iter  {sps:10.0f} samp/s  {gflops:6.1f} GFLOPS")


def bench_infer(name, arch, act_name, out_act, n, iters):
    model = make_mlp(arch, act_name, out_act=out_act)
    model.eval()
    x = torch.rand(n, arch[0], dtype=torch.float32)
    with torch.no_grad():
        _ = model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        dt = time.perf_counter() - t0
    ms = (dt / iters) * 1000.0
    sps = n * iters / dt
    print(f"  {name:<34} N={n:5d} {ms:7.3f} ms/pass  {sps:10.0f} samp/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)

    print(f"=== PyTorch {torch.__version__} Benchmark (FP32, {torch.get_num_threads()} threads) ===")
    print("\nTraining (Forward + Backward + Adam):")
    bench_train("W1 [784,64,64,10] Sig+MSE",         [784, 64, 64, 10],        "sigmoid", "mse", 3000, 10, 100)
    bench_train("W1 [784,64,64,10] Sig+MSE",         [784, 64, 64, 10],        "sigmoid", "mse",  256, 20, 400)
    bench_train("W2 [784,256,256,10] ReLU+CE",       [784, 256, 256, 10],      "relu",    "ce",   256, 10, 200)
    bench_train("W2 [784,256,256,10] ReLU+CE",       [784, 256, 256, 10],      "relu",    "ce",  1024, 10,  80)
    bench_train("W3 [784,512,512,256,10] ReLU+CE",   [784, 512, 512, 256, 10], "relu",    "ce",   256, 10, 100)
    bench_train("W3 [784,512,512,256,10] ReLU+CE",   [784, 512, 512, 256, 10], "relu",    "ce",  1024,  5,  40)
    bench_train("W4 [1024,1024,1024,1024] ReLU+CE", [1024, 1024, 1024, 1024], "relu",    "ce",    64,  5,  40)
    bench_train("W4 [1024,1024,1024,1024] ReLU+CE", [1024, 1024, 1024, 1024], "relu",    "ce",   512,  3,  15)

    print("\nInference (torch.no_grad):")
    bench_infer("W1 [784,64,64,10] Sig",  [784, 64, 64, 10],   "sigmoid", True,  10000, 30)
    bench_infer("W2 [784,256,256,10] ReLU", [784, 256, 256, 10], "relu",  False, 10000, 15)


if __name__ == "__main__":
    main()
