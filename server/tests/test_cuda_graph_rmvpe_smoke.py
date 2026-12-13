"""
CUDA Graph smoke test for the RMVPE network (non-AMP path of ``RMVPE.mel2hidden``).

Run from the ``server`` directory::

    venv\\Scripts\\python.exe test_cuda_graph_rmvpe_smoke.py
    venv\\Scripts\\python.exe test_cuda_graph_rmvpe_smoke.py --precision fp32 --jit

Why this exists: the mel length (hence the network input shape) follows the audio length. mel2hidden
pads frames up to a multiple of 32, so lengths inside one 32-frame (320 ms) bucket share one graph.
This test proves that (a) a steady block size captures exactly one graph and replays it, (b) block-size
drift is bucketed / capped and never raises, (c) the AMP path is never graph-captured, and (d) output
parity and latency vs eager.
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

SR = 16000


def make_audio(device, n_samples, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.arange(n_samples, dtype=torch.float32) / SR
    f0 = 120.0 + 80.0 * torch.rand(1, generator=g)
    sig = 0.3 * torch.sin(2 * torch.pi * f0 * t) + 0.15 * torch.sin(2 * torch.pi * 2 * f0 * t)
    sig = sig + 0.02 * torch.randn(n_samples, generator=g)
    return sig.to(device)


def frames_of(n_samples):
    return 1 + n_samples // 160  # center=True STFT, hop 160


def bench(fn, iters, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return statistics.median(ts), ts[int(len(ts) * 0.95) - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "pretrain", "pitch_extractor", "rmvpe.pt"))
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--seconds", type=float, default=1.0, help="steady-state pitch window length")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-2)
    ap.add_argument("--jit", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return 0
    if not os.path.isfile(args.model):
        print(f"SKIP: RMVPE weights not found: {args.model}")
        return 0

    from voice_changer.common.deviceManager.DeviceManager import DeviceManager
    from voice_changer.common.rmvpe.rmvpe import RMVPE

    dm = DeviceManager.get_instance()
    dm.initialize(0, args.precision == "fp32", not args.jit, False, args.precision)
    dev, dtype = dm.device, dm.get_torch_dtype()
    print(f"device={torch.cuda.get_device_name(dev)} torch={torch.__version__} dtype={dtype} jit={args.jit}")

    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    rm = RMVPE(args.model, is_half=dtype != torch.float32, use_jit_compile=args.jit, device=dev, dtype=dtype, amp_dtype=None)

    def hidden_of(audio):
        mel = rm.mel_extractor(audio.unsqueeze(0), center=True)
        return rm.mel2hidden(mel)

    n = int(args.seconds * SR)
    audios = [make_audio(dev, n, s) for s in (1, 2, 3)]

    # ---- eager reference
    dm.cuda_graph_requested = False
    os.environ.pop("RVC_CUDA_GRAPH", None)
    refs = [hidden_of(a).clone() for a in audios]
    check("graph disabled => no runner created", getattr(rm, "_cuda_graph_runner", None) is None)

    # ---- steady block size: 1 capture, then replays
    dm.cuda_graph_requested = True
    try:
        out0 = hidden_of(audios[0]).clone()
        torch.cuda.synchronize()
        ok = True
    except Exception as e:  # noqa: BLE001
        ok, out0 = False, None
        print(f"       capture raised: {e!r}")
    runner = getattr(rm, "_cuda_graph_runner", None)
    st = runner.stats if runner else {}
    check("warm-up + capture without errors", ok and runner is not None and st["captures"] == 1 and st["failures"] == 0, f"(mel frames={frames_of(n)}, stats={st})")
    if not ok or runner is None:
        return 1

    worst = 0.0
    f0_equal = True
    for a, r in zip(audios, refs):
        h = hidden_of(a)
        torch.cuda.synchronize()
        worst = max(worst, float((h - r).abs().max()))
        f0_equal &= bool(torch.equal(rm.decode(h, 0.03), rm.decode(r, 0.03)))
    check(f"graph vs eager hidden max_diff < {args.tol:g}", worst < args.tol, f"(worst={worst:.3e})")
    check("decoded f0 identical to eager", f0_equal)
    check("steady size: still exactly 1 graph, replays only", runner.stats["captures"] == 1 and runner.stats["replays"] >= 4 and runner.stats["eager"] == 0, f"(stats={runner.stats})")
    check("different audio => different hidden (static input refreshed)", not torch.equal(refs[0], refs[1]))

    # ---- block-size drift: lengths vary in 10 ms steps around the steady size
    before = dict(runner.stats)
    lengths = [n + k * 160 for k in range(-40, 41, 5)]  # +/- 0.4 s
    buckets = sorted({((frames_of(L) - 1) // 32 + 1) * 32 for L in lengths})
    drift_ok = True
    try:
        for L in lengths:
            h = hidden_of(make_audio(dev, L, 7))
            drift_ok &= h.shape[1] == frames_of(L) and bool(torch.isfinite(h).all())
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        drift_ok = False
        print(f"       drift raised: {e!r}")
    new_caps = runner.stats["captures"] - before["captures"]
    check("length drift: no exceptions, output length trimmed correctly", drift_ok)
    check(
        "length drift is bucketed by the 32-frame padding and capped",
        len(runner._entries) <= runner.max_graphs and runner.stats["failures"] == 0 and runner.stats["captures"] <= len(buckets),
        f"(padded buckets={buckets}, graphs={len(runner._entries)}/{runner.max_graphs}, new captures={new_caps}, eager={runner.stats['eager'] - before['eager']})",
    )

    # ---- AMP path must never be captured
    caps_before = runner.stats["captures"] + runner.stats["replays"] + runner.stats["eager"]
    rm.amp_dtype = torch.float16
    try:
        hidden_of(audios[0])
        torch.cuda.synchronize()
        amp_ok = True
    except Exception as e:  # noqa: BLE001
        amp_ok = False
        print(f"       amp raised: {e!r}")
    rm.amp_dtype = None
    check("AMP path stays eager (runner untouched)", amp_ok and caps_before == runner.stats["captures"] + runner.stats["replays"] + runner.stats["eager"])

    # ---- reset releases graphs and recapture works
    runner.reset()
    check("reset() clears graphs", len(runner._entries) == 0)
    h = hidden_of(audios[0])
    torch.cuda.synchronize()
    check("recapture after reset matches eager", float((h - refs[0]).abs().max()) < args.tol and runner.stats["failures"] == 0)

    # ---- latency (steady size)
    a = audios[0]
    dm.cuda_graph_requested = False
    e_med, e_p95 = bench(lambda: hidden_of(a), args.iters)
    dm.cuda_graph_requested = True
    g_med, g_p95 = bench(lambda: hidden_of(a), args.iters)
    print("\nRMVPE (mel + network) latency, ms per call:")
    print(f"  eager  median={e_med:.3f}  p95={e_p95:.3f}")
    print(f"  graph  median={g_med:.3f}  p95={g_p95:.3f}")
    print(f"  speedup (median) x{e_med / g_med:.2f}")
    check("graph not slower than eager (median, 10% slack)", g_med <= e_med * 1.10)

    ok = all(results)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
