import gc
import weakref
from unittest.mock import Mock

import pytest
import torch

from voice_changer.common.TorchUtils import StaticCUDAGraphRunner
from voice_changer.utils.RealtimeGC import RealtimeGCScheduler
from voice_changer.RVC.pipeline.Pipeline import Pipeline
from voice_changer.RVC.RVCr2 import RVCr2


def test_realtime_gc_scheduler_voiced_and_idle_generations():
    scheduler = RealtimeGCScheduler(
        min_voiced_for_idle_gc=1,
        min_idle_interval_sec=0,
        min_idle_frames=1,
        min_idle_duration_sec=0,
        deep_idle_duration_sec=0,
        full_gc_interval_sec=0,
        min_voiced_for_full_gc=1,
        safety_gen0_chunks=1,
        safety_gen1_chunks=2,
    )
    try:
        scheduler.begin_voiced()
        assert not gc.isenabled()
        scheduler.end_voiced()
        assert not gc.isenabled()
        assert scheduler.stats["gen0"] == 1
        scheduler.end_voiced()
        assert scheduler.stats["gen1"] == 1
        scheduler.on_idle_frame()
        assert scheduler.stats["gen2"] == 1
        assert scheduler.stats["last_collected"] >= 0
    finally:
        gc.enable()

    idle_gen1 = RealtimeGCScheduler(
        min_voiced_for_idle_gc=1,
        min_idle_interval_sec=0,
        min_idle_frames=1,
        min_idle_duration_sec=0,
        deep_idle_duration_sec=0,
        min_voiced_for_full_gc=100,
        safety_gen0_chunks=100,
        safety_gen1_chunks=200,
    )
    try:
        idle_gen1.begin_voiced()
        idle_gen1.end_voiced()
        idle_gen1.on_idle_frame()
        assert idle_gen1.stats["gen1"] == 1
    finally:
        gc.enable()


def test_realtime_gc_maintenance_collects_cycles_while_disabled():
    scheduler = RealtimeGCScheduler()
    holder = []
    holder.append(holder)
    del holder
    try:
        scheduler.begin_voiced()
        assert not gc.isenabled()
        scheduler._voiced_chunks_since_gc = 17
        scheduler._voiced_chunks_since_full_gc = 23
        collected = scheduler.collect_maintenance(clear_cuda_cache=False)
        assert collected >= 1
        assert scheduler._voiced_chunks_since_gc == 0
        assert scheduler._voiced_chunks_since_full_gc == 0
        assert scheduler.stats["maintenance"] == 1
        assert scheduler.stats["last_collected"] == collected
    finally:
        gc.enable()


def test_realtime_gc_stream_stop_restores_gc_and_collects_cycles():
    scheduler = RealtimeGCScheduler()
    holder = []
    holder.append(holder)
    del holder
    try:
        scheduler.begin_voiced()
        assert not gc.isenabled()
        collected = scheduler.on_stream_stop(clear_cuda_cache=False)
        assert gc.isenabled()
        assert collected >= 1
        assert scheduler._consecutive_idle_frames == 0
        assert scheduler._idle_since is None
    finally:
        gc.enable()


def test_static_cuda_graph_runner_does_not_keep_bound_owner_alive():
    class Owner:
        def __init__(self):
            self.runner = StaticCUDAGraphRunner(self._fn)

        def _fn(self, value):
            return value

        def __del__(self):
            finalized.append(True)

    finalized = []
    owner = Owner()
    owner_ref = weakref.ref(owner)
    try:
        gc.disable()
        del owner
        assert owner_ref() is None
        assert finalized == [True]
    finally:
        gc.enable()


def test_static_cuda_graph_runner_reuses_capture_stream_without_cublas_growth():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CUDA Graph capture")

    dev = torch.device("cuda", torch.cuda.current_device())
    capture_stream = None
    memory_after_first = None
    a = torch.randn((256, 256), device=dev, dtype=torch.float16)
    b = torch.randn((256, 256), device=dev, dtype=torch.float16)

    for round_idx in range(6):
        runner = StaticCUDAGraphRunner(lambda x, y: x @ y)
        stream = runner._get_capture_stream(dev)
        if capture_stream is None:
            capture_stream = stream
        else:
            assert stream is capture_stream
        runner.run((a, b))
        runner.reset()
        del runner

        if round_idx in (0, 5):
            gc.collect()
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated(dev)
            if round_idx == 0:
                memory_after_first = allocated
            else:
                assert allocated - memory_after_first < 1 * 1024 * 1024


def test_pipeline_close_is_idempotent_and_clears_resources():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._post_graph_runner = Mock()
    pipeline._index_prep_graph_runner = Mock()
    pipeline.inferencer = Mock()
    pipeline._executor = Mock()
    pipeline._cached_plen_tensor = object()
    pipeline._cached_sid_tensor = object()
    pipeline._cached_plen_val = 10
    pipeline._cached_sid_val = 2
    pipeline._f0_gain_cache = object()
    pipeline._nsf_phase = object()
    pipeline._formant_resamplers = {"x": object()}
    pipeline._index_scalar_tensors = {"x": object()}
    pipeline.index = object()
    pipeline.index_reconstruct = object()
    pipeline.big_npy = object()
    pipeline.embedder = object()
    pipeline.pitchExtractor = object()
    pipeline.audio_effects_manager = object()
    pipeline._gpu_index_norms = object()
    pipeline._gpu_index_norms_match = object()
    pipeline._gpu_index_unit = object()
    pipeline._prev_index_delta_raw = object()
    pipeline._prev_index_gate = object()
    pipeline._prev_index_guide = object()
    post_runner = pipeline._post_graph_runner
    index_runner = pipeline._index_prep_graph_runner
    inferencer = pipeline.inferencer
    executor = pipeline._executor

    pipeline.close()
    pipeline.close()

    post_runner.reset.assert_called_once()
    index_runner.reset.assert_called_once()
    inferencer.close.assert_called_once()
    executor.shutdown.assert_called_once_with(wait=False)
    assert pipeline._post_graph_runner is None
    assert pipeline._index_prep_graph_runner is None
    assert pipeline.inferencer is None
    assert pipeline._executor is None
    assert pipeline._cached_plen_tensor is None
    assert pipeline._cached_sid_tensor is None
    assert pipeline._f0_gain_cache is None
    assert pipeline._nsf_phase is None
    assert not pipeline._formant_resamplers
    assert pipeline.index is None
    assert pipeline.big_npy is None
    assert pipeline.embedder is None
    assert pipeline.pitchExtractor is None
    assert pipeline.audio_effects_manager is None


def test_rvc_dispose_pipeline_releases_pipeline_and_runner():
    rvc = RVCr2.__new__(RVCr2)
    rvc.pipeline = Mock()
    rvc._rms_graph_runner = Mock()
    old_pipeline = rvc.pipeline
    runner = rvc._rms_graph_runner

    assert rvc.dispose_pipeline() is True
    assert rvc.pipeline is None
    assert rvc._rms_graph_runner is None
    runner.reset.assert_called_once()
    old_pipeline.close.assert_called_once()
    assert rvc.dispose_pipeline() is False

