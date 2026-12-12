"""
End-to-end streaming profile (on_request, chunk-aligned) with optional torch.profiler.

    venv\\Scripts\\python.exe profile_pipeline.py --graph 1 --precision fp16 --chunk-sec 0.16 --f0 rmvpe
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ["CUDA_PATH"] = ""
os.environ["CUDNN_PATH"] = ""

from const import ROOT_PATH  # noqa: E402

os.chdir(ROOT_PATH)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from voice_changer.VoiceChangerManager import VoiceChangerManager  # noqa: E402



STAGE = {}


def wrap(obj, name, label):
    fn = getattr(obj, name, None)
    if fn is None:
        print("skip", label)
        return
    def w(*a, **k):
        t0 = time.perf_counter()
        with torch.profiler.record_function("STAGE:" + label):
            r = fn(*a, **k)
        STAGE.setdefault(label, []).append((time.perf_counter() - t0) * 1000)
        return r
    setattr(obj, name, w)


def install(vcm):
    vc = vcm.vc
    m = vc.vcmodel
    pl = m.pipeline
    wrap(vc, "process_audio", "A process_audio (total)")
    wrap(m, "inference", "B vcmodel.inference")
    wrap(pl, "exec", "C pipeline.exec")
    wrap(pl, "extract_pitch", "D extract_pitch")
    wrap(pl.pitchExtractor, "extract", "D1 pitchExtractor.extract")
    wrap(pl.embedder, "extract_features", "E embedder (worker thread)")
    wrap(pl, "_search_index_with_gate", "F index search")
    wrap(pl.inferencer, "infer", "G synth infer")
    wrap(m, "apply_post_sola_rms", "H post_sola_rms")
    wrap(vc, "_apply_post_cpu_chain", "I post cpu chain")
    wrap(vc, "_apply_agc_np", "I1 agc np")
    wrap(vc, "_apply_limiter_np", "I2 limiter np")
    wrap(m, "_prepare_16k_input", "J prepare_16k")

def make_audio(sr, sec):
    t = np.arange(int(sr * sec)) / sr
    f0 = 140 + 40 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    a = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = 0.5 * (1 + np.sin(2 * np.pi * 2.5 * t))
    return (0.3 * a * env / 3).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", type=int, default=1)
    p.add_argument("--precision", default="fp16")
    p.add_argument("--chunk-sec", type=float, default=0.16)
    p.add_argument("--f0", default=None)
    p.add_argument("--model-id", default=None)
    p.add_argument("--blocks", type=int, default=150)
    p.add_argument("--profile", type=int, default=0)
    a = p.parse_args()

    vcm = VoiceChangerManager(defer_model_init=True)
    vcm.settings.recordIO = 0
    if a.f0:
        vcm.settings.f0Detector = a.f0
    vcm.settings.inferencePrecision = a.precision
    vcm.settings.forceFp32 = 1 if a.precision == "fp32" else 0
    vcm.settings.useCudaGraph = a.graph
    mid = a.model_id or vcm.settings.activeModelId
    vcm.initialize(mid)
    vcm.device_manager.set_use_cuda_graph(bool(a.graph))
    vcm.device_manager.set_inference_precision(a.precision)
    vcm.initialize(mid)
    vcm.vc.set_audio_effects_manager(None)

    install(vcm)
    sr = int(vcm.settings.inputSampleRate or 48000)
    bs = int(round(a.chunk_sec * sr))
    audio = make_audio(sr, (a.blocks + 20) * a.chunk_sec)
    blocks = [audio[i * bs:(i + 1) * bs] for i in range(a.blocks + 20)]

    print(f"cfg graph={a.graph} prec={a.precision} f0={vcm.settings.f0Detector} chunk={a.chunk_sec}"
          f" extraConvert={vcm.settings.extraConvertSize} graph_effective={vcm.device_manager.use_cuda_graph()}")
    with torch.no_grad():
        for b in blocks[:20]:
            vcm.vc.on_request(b)
        torch.cuda.synchronize()
        ts = []
        if a.profile:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
                for b in blocks[20:50]:
                    vcm.vc.on_request(b)
                torch.cuda.synchronize()
            import collections
            cnt = collections.Counter(); tms = collections.Counter()
            for ev in prof.events():
                if ev.name in ("cudaStreamSynchronize", "cudaMemcpyAsync", "cudaLaunchKernel", "cudaMemcpy", "cudaDeviceSynchronize", "cudaEventSynchronize"):
                    anc = ev; st = []; stage = ""; op = ""
                    while anc is not None:
                        if not op and anc.name.startswith("aten::"): op = anc.name
                        if not stage and anc.name.startswith("STAGE:"): stage = anc.name[6:]
                        if not st and anc.stack:
                            st = [s for s in anc.stack if "voice_changer" in s or "profile_pipeline" in s]
                        anc = anc.cpu_parent
                    st = [stage + " | " + op] + st
                    key = (ev.name, " <- ".join(x.split("server\\")[-1] for x in st[:4]))
                    cnt[key] += 1; tms[key] += ev.cpu_time_total
            for name in ("cudaStreamSynchronize", "cudaMemcpyAsync", "cudaLaunchKernel"):
                print("=====", name, "per-block counts by call site (30 blocks)")
                rows = sorted([(v, k) for k, v in cnt.items() if k[0] == name], reverse=True)[:12]
                for v, k in rows:
                    print(f"{v/30:7.1f}/blk  {tms[k]/30/1000:6.2f}ms/blk  {k[1]}")
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=60))
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15, max_name_column_width=60))
        for b in blocks[20:]:
            t0 = time.perf_counter()
            vcm.vc.on_request(b)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    print('--- stage mean ms (all calls incl. warmup+profile, CPU wall, no sync) ---')
    for k in sorted(STAGE):
        v = STAGE[k][-100:]
        print(f'{k:34s} n={len(v):4d} mean={statistics.mean(v):7.2f} median={statistics.median(v):7.2f} max={max(v):7.2f}')
    ts.sort()
    print(f"on_request ms: median={statistics.median(ts):.2f} mean={statistics.mean(ts):.2f} "
          f"p95={ts[int(len(ts)*.95)]:.2f} max={ts[-1]:.2f}  (budget {a.chunk_sec*1000:.0f} ms)")


if __name__ == "__main__":
    main()

