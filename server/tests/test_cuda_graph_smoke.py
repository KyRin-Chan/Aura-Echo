"""
CUDA Graph smoke test for the RVC v2 synthesizer (and the generic StaticCUDAGraphRunner).

Run from the ``server`` directory with the project venv, e.g.::

    venv\\Scripts\\python.exe test_cuda_graph_smoke.py
    venv\\Scripts\\python.exe test_cuda_graph_smoke.py --precision fp16 --iters 300 --model model_dir/0/suannai40k.safetensors

Checks
------
1. Warm-up + capture completes with no capture/replay failure (stats.failures == 0, captures == 1).
2. Graph output == eager output within tolerance (default max_diff < 1e-2, intended for fp16),
   across several *different* inputs (proves static input buffers are refreshed on every replay).
3. Single-chunk latency, eager vs graph (median / p95 / mean).
4. Shape drift never breaks inference: unseen signatures beyond the cap fall back to eager.

Random noise (torch.randn_like / torch.rand inside the model) is replaced by zeros for the numerical
comparison so the two modes are bit-comparable; the noise-enabled graph is exercised separately
(and is checked to actually produce fresh noise on every replay).
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402


def build_inputs(device, dtype, t_frames, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    feats = torch.randn(1, t_frames, 768, generator=g).to(device=device, dtype=dtype)
    pitch = torch.randint(20, 200, (1, t_frames), generator=g).to(device=device)
    pitchf = (torch.rand(1, t_frames, generator=g) * 300.0 + 100.0).to(device=device, dtype=torch.float32)
    p_len = torch.tensor([t_frames], device=device, dtype=torch.long)
    sid = torch.zeros(1, device=device, dtype=torch.long)
    init_phase = torch.rand(1, generator=g).to(device=device, dtype=torch.float32)
    return feats, p_len, pitch, pitchf, sid, init_phase


def run_once(inf, inputs, skip_head, return_length, formant_length):
    feats, p_len, pitch, pitchf, sid, init_phase = inputs
    return inf.infer(feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length, init_phase=init_phase)


def bench(fn, iters, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "median": statistics.median(times),
        "mean": statistics.fmean(times),
        "p95": times[int(len(times) * 0.95) - 1],
        "min": times[0],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "model_dir", "0", "suannai40k.safetensors"))
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32", "bf16", "amp_fp16"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--frames", type=int, default=200, help="feature frames fed to the synthesizer (100 fps)")
    ap.add_argument("--skip-head", type=int, default=60)
    ap.add_argument("--return-length", type=int, default=100)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-2, help="max abs diff tolerance (eager vs graph)")
    ap.add_argument("--jit", action="store_true", help="enable TorchScript JIT (noise cannot be zeroed in this mode)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return 0
    if not os.path.isfile(args.model):
        print(f"SKIP: model not found: {args.model}")
        return 0

    from voice_changer.common.deviceManager.DeviceManager import DeviceManager
    from voice_changer.RVC.inferencer.RVCInferencerv2 import RVCInferencerv2

    dm = DeviceManager.get_instance()
    dm.initialize(args.device, args.precision == "fp32", not args.jit, False, args.precision)
    dev = dm.device
    dtype = dm.get_torch_dtype()
    print(f"device={torch.cuda.get_device_name(dev)} torch={torch.__version__} precision={dm.get_effective_precision()} jit={args.jit}")

    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    inf = RVCInferencerv2().load_model(args.model)
    sh, rl = args.skip_head, args.return_length
    # fresh NSF noise would differ between eager and graph; zero it for the numerical comparison
    real_randn_like, real_rand = torch.randn_like, torch.rand
    zero_noise = not args.jit
    if zero_noise:
        torch.randn_like = lambda t, **kw: torch.zeros_like(t)
        torch.rand = lambda *a, **kw: torch.zeros(*a, **{k: v for k, v in kw.items() if k != "generator"})

    try:
        # ---------------- 1) eager reference ----------------
        dm.cuda_graph_requested = False
        os.environ.pop("RVC_CUDA_GRAPH", None)
        check("graph disabled => eager path", not dm.use_cuda_graph())
        batches = [build_inputs(dev, dtype, args.frames, seed) for seed in (1, 2, 3)]
        ref = [run_once(inf, b, sh, rl, rl).float().clone() for b in batches]
        torch.cuda.synchronize()

        # ---------------- 2) graph: warm-up/capture ----------------
        dm.cuda_graph_requested = True
        check("graph enabled", dm.use_cuda_graph())
        t0 = time.perf_counter()
        try:
            out0 = run_once(inf, batches[0], sh, rl, rl).float().clone()
            torch.cuda.synchronize()
            cap_ok = True
        except Exception as e:  # noqa: BLE001
            cap_ok, out0 = False, None
            print(f"       capture raised: {e!r}")
        runner = getattr(inf, "_cuda_graph_runner", None)
        st = runner.stats if runner else {}
        check(
            "warm-up + capture without errors",
            cap_ok and runner is not None and st["captures"] == 1 and st["failures"] == 0,
            f"(first call {(time.perf_counter() - t0) * 1000:.0f} ms, stats={st})",
        )
        if not cap_ok or runner is None or st["captures"] != 1:
            print("Cannot continue: capture failed.")
            return 1

        # ---------------- 3) numerical parity ----------------
        worst = 0.0
        for b, r in zip(batches, ref):
            out = run_once(inf, b, sh, rl, rl).float()
            torch.cuda.synchronize()
            d = (out - r).abs()
            worst = max(worst, float(d.max()))
            print(f"       shape={tuple(out.shape)} max_diff={float(d.max()):.3e} mean_diff={float(d.mean()):.3e} ref_absmax={float(r.abs().max()):.3f}")
        if zero_noise:
            check(f"graph vs eager max_diff < {args.tol:g}", worst < args.tol, f"(worst={worst:.3e})")
        else:
            print("       (JIT mode: noise not zeroed, numerical comparison is informational only)")
        check("replays happened on static buffers", runner.stats["replays"] >= len(batches), f"(stats={runner.stats})")
        check("outputs independent between replays", not torch.equal(out0, ref[1]) or torch.equal(ref[0], ref[1]))

        # ---------------- 3b) RNG inside the graph must stay live ----------------
        if zero_noise:
            torch.randn_like, torch.rand = real_randn_like, real_rand
            try:
                # new signature (different return_length) => captured with real RNG kernels
                a = run_once(inf, batches[0], sh, rl - 10, rl - 10).float().clone()
                b2 = run_once(inf, batches[0], sh, rl - 10, rl - 10).float().clone()
                torch.cuda.synchronize()
                check(
                    "RNG advances between replays (fresh noise per call)",
                    not torch.equal(a, b2) and bool(torch.isfinite(a).all()),
                    f"(max |a-b|={float((a - b2).abs().max()):.3e})",
                )
            finally:
                torch.randn_like = lambda t, **kw: torch.zeros_like(t)
                torch.rand = lambda *a_, **kw: torch.zeros(*a_, **{k: v for k, v in kw.items() if k != "generator"})

        # ---------------- 4) shape drift safety ----------------
        before = dict(runner.stats)
        try:
            for extra in range(1, 8):  # more distinct scalars than max_graphs
                run_once(inf, batches[0], sh, rl - extra, rl - extra)
            torch.cuda.synchronize()
            drift_ok = True
        except Exception as e:  # noqa: BLE001
            drift_ok = False
            print(f"       drift raised: {e!r}")
        check(
            "shape drift falls back to eager (graphs capped)",
            drift_ok and len(runner._entries) <= runner.max_graphs and runner.stats["eager"] > before["eager"],
            f"(entries={len(runner._entries)}/{runner.max_graphs}, stats={runner.stats})",
        )

        # ---------------- 5) latency ----------------
        b = batches[0]
        dm.cuda_graph_requested = False
        eager = bench(lambda: run_once(inf, b, sh, rl, rl), args.iters)
        dm.cuda_graph_requested = True
        graph = bench(lambda: run_once(inf, b, sh, rl, rl), args.iters)
        print("\nSingle-chunk synthesizer latency (ms, sync per call):")
        print(f"  {'mode':<8}{'median':>9}{'mean':>9}{'p95':>9}{'min':>9}")
        for n, s in (("eager", eager), ("graph", graph)):
            print(f"  {n:<8}{s['median']:>9.3f}{s['mean']:>9.3f}{s['p95']:>9.3f}{s['min']:>9.3f}")
        print(f"  speedup (median): x{eager['median'] / graph['median']:.2f}  (p95: x{eager['p95'] / graph['p95']:.2f})")
        check("graph not slower than eager (median, 10% slack)", graph["median"] <= eager["median"] * 1.10)
    finally:
        torch.randn_like, torch.rand = real_randn_like, real_rand

    ok = all(results)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
