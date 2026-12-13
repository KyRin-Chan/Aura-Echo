"""
Equivalence + speed check for the post-RMS and ORT-embedder CUDA Graphs on a real recording.

    venv\\Scripts\\python.exe test_cuda_graph_pipeline_equiv.py --wav sound_dir/zzz_003386.wav
"""
import argparse
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ["CUDA_PATH"] = ""
os.environ["CUDNN_PATH"] = ""
from const import ROOT_PATH  # noqa: E402

os.chdir(ROOT_PATH)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")
    if not ok:
        FAILS.append(name)


def load(path, sr, max_sec):
    d, fs = sf.read(path, dtype="float32", always_2d=True)
    a = d.mean(1)
    if fs != sr:
        g = math.gcd(sr, fs)
        a = resample_poly(a, sr // g, fs // g).astype(np.float32)
    return a[: int(max_sec * sr)]


def timeit(fn, n=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="sound_dir/zzz_003386.wav")
    ap.add_argument("--chunk-sec", type=float, default=0.16)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--f0", default="rmvpe")
    ap.add_argument("--sec", type=float, default=12.0)
    a = ap.parse_args()

    from voice_changer.VoiceChangerManager import VoiceChangerManager
    from voice_changer.common.AudioDSP import apply_speech_rms_envelope
    from voice_changer.common.TorchUtils import StaticCUDAGraphRunner

    vcm = VoiceChangerManager(defer_model_init=True)
    vcm.settings.recordIO = 0
    vcm.settings.f0Detector = a.f0
    vcm.settings.inferencePrecision = a.precision
    vcm.settings.forceFp32 = 1 if a.precision == "fp32" else 0
    dm = vcm.device_manager
    dm.set_inference_precision(a.precision)
    dm.set_use_cuda_graph(True)
    vcm.initialize(vcm.settings.activeModelId)
    vcm.vc.set_audio_effects_manager(None)
    sr = int(vcm.settings.inputSampleRate or 48000)
    audio = load(a.wav, sr, a.sec)
    bs = int(round(a.chunk_sec * sr))
    n_blocks = len(audio) // bs
    blocks = [audio[i * bs:(i + 1) * bs] for i in range(n_blocks)]
    print(f"wav={a.wav} blocks={n_blocks} chunk={a.chunk_sec}s device={dm.device} precision={a.precision}")
    pl = vcm.vc.vcmodel.pipeline
    emb = pl.embedder

    # ---------- 1. embedder (ORT CUDA Graph) ----------
    print("\n== embedder ==")
    check("embedder graph-capable session", getattr(emb, "_graph_capable", False))
    a16 = load(a.wav, 16000, a.sec)
    n = next(iter(emb._graph_entries))[0][1] if emb._graph_entries else 16000 * 3 + 160 * 8
    print('embedder input samples:', n)
    segs = [torch.from_numpy(a16[i:i + n]).to("cuda", torch.float16).view(1, -1)
            for i in range(0, len(a16) - n, 16000 // 2)][:8]
    dm.set_use_cuda_graph(False)
    refs = [emb.extract_features(s, 12, True).clone() for s in segs]
    dm.set_use_cuda_graph(True)
    outs = [emb.extract_features(s, 12, True).clone() for s in segs]
    worst = max((o.float() - r.float()).abs().max().item() for o, r in zip(outs, refs))
    check("embedder graph == eager on real audio (8 different inputs)", worst == 0.0, f"worst={worst:.3e}")
    check("embedder replays happened", emb.cuda_graph_stats["replays"] >= len(segs), str(emb.cuda_graph_stats))
    s0 = segs[0]
    dm.set_use_cuda_graph(False)
    t_e = timeit(lambda: emb.extract_features(s0, 12, True))
    dm.set_use_cuda_graph(True)
    t_g = timeit(lambda: emb.extract_features(s0, 12, True))
    print(f"embedder ms: eager={t_e:.2f} graph={t_g:.2f} (x{t_e / t_g:.2f})")
    check("embedder graph faster", t_g < t_e)
    odd = segs[0][:, : n - 320]  # a different shape than the captured graph
    dm.set_use_cuda_graph(False)
    r_odd = emb.extract_features(odd, 12, True).clone()
    dm.set_use_cuda_graph(True)
    o_odd = emb.extract_features(odd, 12, True).clone()
    check("extra shape falls back to eager correctly", (r_odd.float() - o_odd.float()).abs().max().item() == 0.0)

    # ---------- 2. post-RMS envelope ----------
    print("\n== post rms envelope ==")
    model_sr = int(vcm.settings.outputSampleRate or 48000)
    out_block = int(round(a.chunk_sec * model_sr))
    ref16 = load(a.wav, 16000, a.sec)
    blk16 = int(round(a.chunk_sec * 16000))
    # synthetic "model output": input resampled to model_sr with gain wobble + noise
    mo = load(a.wav, model_sr, a.sec)
    mo = mo * (0.6 + 0.4 * np.sin(np.arange(len(mo)) / model_sr * 3.1)).astype(np.float32)
    vc_conf = torch.rand(blk16 // 2, device="cuda")
    runner = StaticCUDAGraphRunner(
        lambda *t: apply_speech_rms_envelope(t[0], t[1], model_sr=model_sr, rms_mix_rate=0.4,
                                             prev_gain=t[2], hop_samples=None, voicing_conf=t[3]),
        warmup_steps=3, name="t", max_graphs=4)
    pg_e = pg_g = None
    worst = 0.0
    wg = 0.0
    nb = min(len(ref16) // blk16, len(mo) // out_block) - 1
    for i in range(nb):
        r = torch.from_numpy(ref16[i * blk16:(i + 1) * blk16]).cuda()
        m = torch.from_numpy(mo[i * out_block:(i + 1) * out_block]).cuda()
        se, pg_e = apply_speech_rms_envelope(r, m.clone(), model_sr, 0.4, pg_e, None, voicing_conf=vc_conf)
        if pg_g is None:
            sg, pg_g = apply_speech_rms_envelope(r, m.clone(), model_sr, 0.4, pg_g, None, voicing_conf=vc_conf)
        else:
            sg, pg_g = runner.run((r, m.clone(), pg_g, vc_conf))
        worst = max(worst, (se - sg).abs().max().item())
        wg = max(wg, (pg_e - pg_g).abs().max().item())
    check("rms envelope graph == eager over stateful stream", worst < 1e-5 and wg < 1e-6,
          f"max_out_diff={worst:.3e} max_gain_diff={wg:.3e} blocks={nb} stats={runner.stats}")

    # ---------- 3. end-to-end ----------
    print("\n== end-to-end on real audio ==")

    def run(graph, seed=0):
        dm.set_use_cuda_graph(graph)
        vcm.update_settings("useCudaGraph", int(graph)) if False else None
        emb.sync_cuda_graph()
        vcm.vc.vcmodel.reset_state() if hasattr(vcm.vc.vcmodel, "reset_state") else None
        torch.manual_seed(seed)
        outs, ts = [], []
        with torch.no_grad():
            for b in blocks:
                t0 = time.perf_counter()
                o, _, _ = vcm.vc.on_request(b)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
                outs.append(np.asarray(o, dtype=np.float32).reshape(-1))
        return np.concatenate(outs), ts

    run(False)  # warm
    e1, t_e1 = run(False)
    e2, t_e2 = run(False)
    g1, t_g1 = run(True)
    g2, t_g2 = run(True)
    n = min(len(e1), len(g1))

    def snr(x, y):
        d = x[:n] - y[:n]
        return 10 * math.log10((np.sum(x[:n] ** 2) + 1e-12) / (np.sum(d ** 2) + 1e-12))

    print(f"eager-vs-eager  : SNR={snr(e1, e2):6.1f} dB max|d|={np.abs(e1[:n]-e2[:n]).max():.4f}")
    print(f"graph-vs-eager  : SNR={snr(e1, g1):6.1f} dB max|d|={np.abs(e1[:n]-g1[:n]).max():.4f}")
    print(f"graph-vs-graph  : SNR={snr(g1, g2):6.1f} dB max|d|={np.abs(g1[:n]-g2[:n]).max():.4f}")
    for nm, (x, y) in {"e1-e2": (e1, e2), "e2-g1": (e2, g1), "e1-g1": (e1, g1)}.items():
        idx = np.nonzero(np.abs(x[:n] - y[:n]) > 1e-6)[0]
        print(f"{nm}: {len(idx)} differing samples; first block={idx[0] // (n // n_blocks) if len(idx) else None}")
    print(f"eager out RMS={np.sqrt(np.mean(e1**2)):.4f} graph out RMS={np.sqrt(np.mean(g1**2)):.4f}")
    base = snr(e1, e2)
    check("graph-vs-eager SNR within 3 dB of eager run-to-run noise floor", snr(e1, g1) > base - 3.0,
          f"(floor {base:.1f} dB)")
    print(f"on_request ms: eager median={statistics.median(t_e1 + t_e2):.2f} p95={sorted(t_e1 + t_e2)[int(.95 * len(t_e1 + t_e2))]:.2f}"
          f" | graph median={statistics.median(t_g1 + t_g2):.2f} p95={sorted(t_g1 + t_g2)[int(.95 * len(t_g1 + t_g2))]:.2f}")
    rr = getattr(vcm.vc.vcmodel, "_rms_graph_runner", None)
    pr = getattr(pl, "_post_graph_runner", None)
    print("rms graph stats:", rr.stats if rr else None, "| embedder stats:", emb.cuda_graph_stats)
    print("pitch-post graph stats:", pr.stats if pr else None)
    check("pitch-post graph replayed", pr is not None and pr.stats["replays"] > 100 and pr.stats["failures"] == 0)
    check("no graph failures", (rr is None or rr.stats["failures"] == 0) and emb.cuda_graph_stats["failures"] == 0)
    print("\nRESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
