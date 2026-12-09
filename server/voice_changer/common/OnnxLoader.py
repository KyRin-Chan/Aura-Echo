import onnx
import os
from xxhash import xxh128
from utils.hasher import compute_hash

from onnx import ModelProto
from onnxruntime.quantization import QuantType, quantize_dynamic, quant_pre_process
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
from onnxruntime.transformers.fusion_utils import FusionUtils
from onnxruntime.transformers.onnx_model import OnnxModel

import logging
logger = logging.getLogger(__name__)

def load_onnx_model(fpath: str, is_half: bool, quantize: bool = False) -> ModelProto:
    if is_half:
        return load_cached_fp16_model(fpath)
    if quantize:
        return load_cached_quantized_model(fpath)
    return onnx.load(fpath)

def load_cached_quantized_model(fpath: str) -> ModelProto:
    hashfile = f'{fpath}.xxh128.txt'
    try:
        with open(hashfile, 'r', encoding='utf-8') as f:
            original_hash = f.read()
    except FileNotFoundError:
        original_hash = None
    fname, _ = os.path.splitext(os.path.basename(fpath))
    q8_fpath = os.path.join(os.path.dirname(fpath), f'{fname}.q8.onnx')
    if original_hash is None or not os.path.exists(q8_fpath):
        logger.info('Quantizing model...')
        _quantize(fpath, q8_fpath)
        with open(fpath, 'rb') as f:
            computed_hash = compute_hash(f, xxh128())
        with open(hashfile, 'w', encoding='utf-8') as f:
            f.write(computed_hash)
        model = onnx.load(q8_fpath)
        logger.info('Done!')
    else:
        with open(fpath, 'rb') as f:
            computed_hash = compute_hash(f, xxh128())
        if computed_hash != original_hash:
            logger.info('Original model has changed. Regenerating quantized model...')
            _quantize(fpath, q8_fpath)
            with open(hashfile, 'w', encoding='utf-8') as f:
                f.write(computed_hash)
            model = onnx.load(q8_fpath)
            logger.info('Done!')
        else:
            model = onnx.load(q8_fpath)
    return model

def _quantize(fpath: str, q8_fpath: str):
    quant_pre_process(
        input_model=fpath,
        output_model_path=q8_fpath,
    )
    quantize_dynamic(
        model_input=q8_fpath,
        model_output=q8_fpath,
        op_types_to_quantize=["MatMul", "Attention"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        extra_options={"WeightSymmetric": False, "MatMulConstBOnly": True},
    )

_FP16_CACHE_VERSION = "fp16_v3"
_FP16_OP_BLOCK_LIST = sorted(
    set(DEFAULT_OP_BLOCK_LIST)
    | {
        "GRU",
        "LayerNormalization",
        "SimplifiedLayerNormalization",
        "SkipLayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "Softmax",
        "ReduceMean",
        "ReduceSum",
        "Pow",
        "Sqrt",
    }
)


def load_cached_fp16_model(fpath: str) -> ModelProto:
    hashfile = f'{fpath}.xxh128.txt'
    try:
        with open(hashfile, 'r', encoding='utf-8') as f:
            original_hash = f.read()
    except FileNotFoundError:
        original_hash = None
    fname, _ = os.path.splitext(os.path.basename(fpath))
    fp16_fpath = os.path.join(os.path.dirname(fpath), f'{fname}.fp16.onnx')
    with open(fpath, 'rb') as f:
        computed_hash = f"{_FP16_CACHE_VERSION}:{compute_hash(f, xxh128())}"
    if original_hash is None or not os.path.exists(fp16_fpath):
        logger.info('Converting model to FP16...')
        model = convert_fp16(onnx.load(fpath))
        onnx.save(model, fp16_fpath)
        with open(hashfile, 'w', encoding='utf-8') as f:
            f.write(computed_hash)
        logger.info('Done!')
    elif computed_hash != original_hash:
        logger.info('Original model or FP16 policy has changed. Regenerating FP16 model...')
        model = convert_fp16(onnx.load(fpath))
        onnx.save(model, fp16_fpath)
        with open(hashfile, 'w', encoding='utf-8') as f:
            f.write(computed_hash)
        logger.info('Done!')
    else:
        model = onnx.load(fp16_fpath)
    return model


def convert_fp16(model: ModelProto) -> ModelProto:
    # Ensure every node has a unique non-empty name so float16.py does not generate
    # colliding `_input_cast_0` / `_output_cast_0` tensor names across blocked ops.
    used_names = {n.name for n in model.graph.node if n.name}
    for idx, node in enumerate(model.graph.node):
        if not node.name:
            candidate = f"{node.op_type}_fp16_{idx}"
            while candidate in used_names:
                candidate = f"{candidate}_{idx}"
            node.name = candidate
            used_names.add(candidate)

    model_fp16 = convert_float_to_float16(
        model,
        keep_io_types=False,
        op_block_list=_FP16_OP_BLOCK_LIST,
    )
    wrapped_fp16_model = OnnxModel(model_fp16)
    fusion_utils = FusionUtils(wrapped_fp16_model)
    fusion_utils.remove_cascaded_cast_nodes()
    fusion_utils.remove_useless_cast_nodes()
    wrapped_fp16_model.topological_sort()
    return wrapped_fp16_model.model
