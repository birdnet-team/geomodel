"""Export a release checkpoint to the formats other software loads.

    python convert.py --checkpoint release/BirdNET+_Geomodel_V4.1_Global_17K.pt --outdir exports \
        --formats onnx onnx_fp16 onnx_int8 torchscript

Every export takes one float32 tensor ``(batch, 3)`` with the columns latitude,
longitude and week (1-48) and returns one score per species, in label order. The
score curve, floors and caps stored in the checkpoint (``package.py``) are part of
the exported graph, so each file is a complete model: it returns the same scores as
``predict.py`` with no code around it.

Formats:
    onnx         ONNX, float32
    onnx_fp16    ONNX, weight matrices stored as float16, computed in float32
    onnx_int8    ONNX, weight matrices stored as int8 (one scale per output channel),
                 computed in float32: the smallest file, scores within about 0.2
    tflite       TensorFlow Lite, float32
    tflite_fp16  TensorFlow Lite with float16 weights
    tflite_int8  TensorFlow Lite dynamic-range INT8 (activations rounded too; not
                 recommended, scores far from the data can move a lot)
    tf           TensorFlow SavedModel
    torchscript  TorchScript (traced); --torchscript-logits returns logits instead of scores
    all          all of the above

Each export is checked against PyTorch on a fixed set of places and weeks and
fails if the largest score difference exceeds the format's tolerance. The label
file next to the checkpoint and the model license are copied to the output folder.

For the published release files, the BirdNET model converter
(https://github.com/birdnet-team/model-converter) adds LiteRT models with built-in
operators only and Core ML.
"""

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model.io import curve_terms, find_labels, model_from_config


# ---------------------------------------------------------------------------
# Export wrapper: (lat, lon, week) in a single tensor
# ---------------------------------------------------------------------------


class ExportWrapper(nn.Module):
    """Takes a ``(batch, 3)`` tensor and returns one score per species.

    Column order: ``[latitude_degrees, longitude_degrees, week_number]``.

    With ``apply_sigmoid=True`` (default) the output is scores; with ``False``
    it is logits, so a downstream runtime can apply its own activation.
    """

    def __init__(
        self,
        model: nn.Module,
        apply_sigmoid: bool = True,
        score_floor: torch.Tensor | None = None,
        score_curve: dict | None = None,
        score_cap: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = model
        self.apply_sigmoid = apply_sigmoid
        # Optional score curve for models trained on encounter rates: the model's
        # sigmoid output is a rate r, and the exported score is
        #   logit(score) = logit(anchor) + steepness * (log10 r - log10 f0)
        # so a species reported on a fraction f0 of checklists scores `anchor`.
        if score_curve is not None:
            self.curve_gain, offset = curve_terms(score_curve)
            if np.ndim(offset):  # one anchor per species
                n_out = model.species_head.head[-1].out_features
                if len(offset) != n_out:
                    raise ValueError(f"score_curve has {len(offset)} anchors for {n_out} outputs")
                self.register_buffer("curve_offset", torch.as_tensor(offset, dtype=torch.float32))
            else:
                self.curve_offset = offset
        else:
            self.curve_gain = None
        # Optional per-species minimum score (e.g. humans and domestic animals,
        # which occur almost everywhere). Applied in logit space so that it holds
        # for score and logit outputs alike; 0 means no floor.
        if score_floor is not None:
            floor = score_floor.float().clamp(0.0, 0.999)
            floor_logit = torch.where(
                floor > 0, torch.logit(floor.clamp_min(1e-6)), torch.full_like(floor, -1e4)
            )
            self.register_buffer("floor_logit", floor_logit)
        else:
            self.floor_logit = None
        # Optional per-species maximum score (e.g. domestic animals, which should
        # pass everywhere without topping the list); 1 means no cap.
        if score_cap is not None:
            cap = score_cap.float()
            cap_logit = torch.where(
                cap < 1, torch.logit(cap.clamp(1e-6, 0.999)), torch.full_like(cap, 1e4)
            )
            self.register_buffer("cap_logit", cap_logit)
        else:
            self.cap_logit = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lat = x[:, 0]
        lon = x[:, 1]
        week = x[:, 2]
        logits = self.model(lat, lon, week, return_env=False)["species_logits"]
        if self.curve_gain is not None:
            # log(sigmoid(z)) = -softplus(-z), numerically stable for any z
            logits = self.curve_offset - self.curve_gain * nn.functional.softplus(-logits)
        if self.floor_logit is not None:
            logits = torch.maximum(logits, self.floor_logit)
        if self.cap_logit is not None:
            logits = torch.minimum(logits, self.cap_logit)
        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


# ---------------------------------------------------------------------------
# Reference data for validation
# ---------------------------------------------------------------------------


def _make_reference_inputs(n: int = 200) -> np.ndarray:
    """Fixed random places and weeks for validation.

    Returns:
        ``(n, 3)`` float32 array with the columns lat, lon, week.
    """
    rng = np.random.RandomState(42)
    lats = rng.uniform(-90, 90, size=n).astype(np.float32)
    lons = rng.uniform(-180, 180, size=n).astype(np.float32)
    weeks = rng.randint(1, 49, size=n).astype(np.float32)  # 1–48
    return np.stack([lats, lons, weeks], axis=1)


def _pytorch_reference(
    wrapper: ExportWrapper, inputs: np.ndarray, device: torch.device
) -> np.ndarray:
    """Run the PyTorch wrapper and return its scores as numpy."""
    wrapper.eval()
    with torch.no_grad():
        x = torch.from_numpy(inputs).to(device)
        return wrapper(x).cpu().numpy()


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------


def _validate(
    reference: np.ndarray, exported: np.ndarray, tol: float
) -> tuple[bool, float]:
    """Compare exported output to PyTorch reference.

    Returns a ``(passed, max_diff)`` tuple where *passed* is ``True`` if the
    max absolute difference is within *tol*.
    """
    diff = np.abs(reference - exported)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    print(
        f"  Validation — max diff: {max_diff:.6f}  mean diff: {mean_diff:.6f}  ", end=""
    )
    return max_diff <= tol, max_diff


# ---------------------------------------------------------------------------
# Shared ONNX export helper
# ---------------------------------------------------------------------------


def _torch_onnx_export(wrapper: nn.Module, dummy: torch.Tensor, path: Path) -> None:
    """Run ``torch.onnx.export`` with two harmless warnings suppressed.

    * *dynamic_axes + dynamo*: PyTorch >= 2.6 defaults to the dynamo-based
      exporter, which emits a ``UserWarning`` when ``dynamic_axes`` is used.
      The traditional exporter handles ``dynamic_axes`` correctly, and the
      warning does not apply to this model.
    * *LeafSpec deprecation*: a ``FutureWarning`` from ``copyreg`` during
      dynamo decomposition. It is internal to PyTorch and does not affect the
      exported model.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*dynamic_axes.*dynamo.*", category=UserWarning
        )
        warnings.filterwarnings(
            "ignore", message=r".*LeafSpec.*", category=FutureWarning
        )
        torch.onnx.export(
            wrapper,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["probabilities"],
            dynamic_axes={"input": {0: "batch"}, "probabilities": {0: "batch"}},
            opset_version=18,
        )
    _strip_onnx_debug_metadata(path)


def _strip_torchscript_debug(path: Path) -> None:
    """Remove the ``*.debug_pkl`` entries of a saved TorchScript file.

    They map the graph to source lines of the machine that traced it (absolute
    paths) and are not needed to load or run the module.
    """
    import shutil
    import tempfile
    import zipfile

    with zipfile.ZipFile(path) as src:
        entries = [i for i in src.infolist() if not i.filename.endswith(".debug_pkl")]
        if len(entries) == len(src.infolist()):
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as dst:
                for info in entries:
                    dst.writestr(info, src.read(info.filename))
    shutil.copymode(path, tmp.name)
    shutil.move(tmp.name, path)


def _strip_onnx_debug_metadata(path: Path) -> None:
    """Remove exporter debug metadata from every node.

    The dynamo-based exporter stores a Python stack trace on every node
    (``pkg.torch.onnx.stack_trace``, with absolute paths of the machine that
    ran the export) plus module names, FX node names and name scopes
    (``namespace``, ``pkg.torch.onnx.*``): about 0.15 MB for this model.
    None of it affects inference, so it is dropped before the model is
    published.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)

    def _clean(graph) -> None:
        for node in graph.node:
            del node.metadata_props[:]
            node.doc_string = ""
            for attr in node.attribute:
                if attr.HasField("g"):
                    _clean(attr.g)
                for sub in attr.graphs:
                    _clean(sub)

    _clean(model.graph)
    for fn in model.functions:
        for node in fn.node:
            del node.metadata_props[:]
    onnx.save(model, str(path))


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------


def _export_onnx(
    wrapper: ExportWrapper,
    ref_inputs: np.ndarray,
    ref_outputs: np.ndarray,
    outdir: Path,
    fp16: bool,
    tol: float,
    device: torch.device,
) -> tuple[bool, float]:
    """Export to ONNX format.

    Args:
        wrapper: Export-ready model wrapper.
        ref_inputs: Reference input array ``(n, 3)`` for validation.
        ref_outputs: Expected scores from PyTorch.
        outdir: Output directory.
        fp16: If ``True``, store the weight matrices as float16.
        tol: Base numerical tolerance for FP32 validation.
        device: Torch device.
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        print(e)
        return False, float("nan")

    tag = "onnx_fp16" if fp16 else "onnx"
    path = outdir / f"geomodel{'_fp16' if fp16 else ''}.onnx"
    print(f"\n[{tag}] Exporting to {path}")

    dummy = torch.randn(1, 3, device=device)
    wrapper.eval()

    _torch_onnx_export(wrapper, dummy, path)

    # Merge external data into a single .onnx file
    data_path = Path(str(path) + ".data")
    if data_path.exists():
        model_proto = onnx.load(str(path), load_external_data=True)
        data_path.unlink()
        onnx.save(model_proto, str(path), save_as_external_data=False)

    if fp16:
        model_proto = onnx.load(str(path))
        n = _fp16_weights(model_proto)
        onnx.save(model_proto, str(path))
        print(f"  {n} weight matrices stored as float16 (computed in float32)")

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    exported = sess.run(None, {"input": ref_inputs.astype(np.float32)})[0]
    effective_tol = max(tol, 0.01) if fp16 else tol
    passed, max_diff = _validate(ref_outputs, exported, effective_tol)

    total_bytes = path.stat().st_size
    size_mb = total_bytes / (1024 * 1024)
    print(f"  File size: {size_mb:.1f} MB")
    return passed, max_diff


def _weight_matrices(model_proto):
    """MatMul / Gemm weight initializers with at least 4096 values, with the axis of their output channels."""
    from onnx import numpy_helper as nh

    users: dict[str, list] = {}
    for node in model_proto.graph.node:
        for k, name in enumerate(node.input):
            users.setdefault(name, []).append((node, k))
    for init in list(model_proto.graph.initializer):
        w = nh.to_array(init)
        if w.ndim != 2 or w.dtype != np.float32 or w.size < 4096:
            continue
        uses = users.get(init.name, [])
        if not uses or not all(n.op_type in ("MatMul", "Gemm") and k == 1 for n, k in uses):
            continue
        trans_b = any(a.name == "transB" and a.i for n, _ in uses if n.op_type == "Gemm" for a in n.attribute)
        yield init, w, 0 if trans_b else 1


def _fp16_weights(model_proto) -> int:
    """Store the large weight matrices as float16 followed by a Cast to float32.

    The file is about half the size of FP32 while all arithmetic stays in float32,
    which keeps scores within about 0.01 of FP32. Returns the number of matrices.
    """
    from onnx import TensorProto, helper
    from onnx import numpy_helper as nh

    graph = model_proto.graph
    casts = []
    for init, w, _ in _weight_matrices(model_proto):
        if np.abs(w).max() > np.finfo(np.float16).max:
            continue
        graph.initializer.remove(init)
        graph.initializer.append(nh.from_array(w.astype(np.float16), init.name + "_fp16"))
        casts.append(helper.make_node("Cast", [init.name + "_fp16"], [init.name], to=TensorProto.FLOAT,
                                      name=init.name + "_cast"))
    for node in reversed(casts):
        graph.node.insert(0, node)
    del graph.value_info[:]
    return len(casts)


def _int8_weight_only(model_proto) -> int:
    """Store every MatMul / Gemm weight matrix as int8, one scale per output channel.

    Each weight becomes an int8 initializer followed by a ``DequantizeLinear``
    node, so the file holds about one byte per parameter while all arithmetic
    stays in float32.  Unlike ONNX Runtime's dynamic quantization, activations
    are not rounded to 8 bits: that rounding is what pushes some scores up at
    places far from the training data (e.g. open ocean).  Returns the number of
    matrices converted.
    """
    from onnx import helper
    from onnx import numpy_helper as nh

    graph = model_proto.graph
    dq_nodes = []
    for init, w, axis in _weight_matrices(model_proto):  # axis: output channels of the B matrix
        scale = np.abs(w).max(axis=1 - axis) / 127.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round(w / np.expand_dims(scale, 1 - axis)), -127, 127).astype(np.int8)
        graph.initializer.remove(init)
        graph.initializer.extend([
            nh.from_array(q, init.name + "_int8"),
            nh.from_array(scale.astype(np.float32), init.name + "_scale"),
            nh.from_array(np.zeros_like(scale, dtype=np.int8), init.name + "_zero"),
        ])
        dq_nodes.append(helper.make_node(
            "DequantizeLinear",
            [init.name + "_int8", init.name + "_scale", init.name + "_zero"],
            [init.name],
            axis=axis,
            name=init.name + "_dequantize",
        ))
    for node in reversed(dq_nodes):
        graph.node.insert(0, node)
    del graph.value_info[:]
    return len(dq_nodes)


def _export_onnx_int8(
    wrapper: ExportWrapper,
    ref_inputs: np.ndarray,
    ref_outputs: np.ndarray,
    outdir: Path,
    tol: float,
    device: torch.device,
) -> tuple[bool, float]:
    """Export to ONNX with int8 weights (weight-only, per output channel).

    The smallest ONNX variant: about one byte per parameter.  See
    ``_int8_weight_only`` for why activations are kept in float32.
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        print(e)
        return False, float("nan")

    path = outdir / "geomodel_int8.onnx"
    print(f"\n[onnx_int8] Exporting to {path}")
    wrapper.eval()
    _torch_onnx_export(wrapper, torch.randn(1, 3, device=device), path)
    model_proto = onnx.load(str(path), load_external_data=True)
    data_path = Path(str(path) + ".data")
    if data_path.exists():
        data_path.unlink()
    n = _int8_weight_only(model_proto)
    onnx.save(model_proto, str(path), save_as_external_data=False)
    print(f"  Stored {n} weight matrices as int8")

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    exported = sess.run(None, {"input": ref_inputs.astype(np.float32)})[0].astype(np.float32)
    # Int8 weights shift individual scores by a few hundredths, rarely up to ~0.2
    passed, max_diff = _validate(ref_outputs, exported, max(tol, 0.25))
    print(f"  File size: {path.stat().st_size / (1024 * 1024):.2f} MB")
    return passed, max_diff


# ---------------------------------------------------------------------------
# TorchScript export
# ---------------------------------------------------------------------------


def _export_torchscript(
    model: nn.Module,
    ref_inputs: np.ndarray,
    ref_outputs: np.ndarray,
    outdir: Path,
    tol: float,
    device: torch.device,
    apply_sigmoid: bool = True,
    score_floor: torch.Tensor | None = None,
    score_curve: dict | None = None,
    score_cap: torch.Tensor | None = None,
) -> tuple[bool, float]:
    """Export to a traced, frozen TorchScript module.

    Writes ``geomodel.pt``, a serialized ``ScriptModule`` that ``torch.jit.load``
    opens directly (a training checkpoint is a plain ``dict``). The traced graph
    takes a single ``(batch, 3)`` tensor with columns ``[latitude, longitude, week]``
    and returns ``(batch, n_species)``.

    Args:
        model: The loaded :class:`BirdNETGeoModel` (unwrapped).
        ref_inputs: Reference input array ``(n, 3)`` for validation.
        ref_outputs: Expected scores from PyTorch.
        outdir: Output directory.
        tol: Numerical tolerance.  Tracing is the same FP32 computation as
            the reference, so the difference should be within this.
        device: Torch device.
        apply_sigmoid: If ``True`` (default), the traced graph returns scores, like
            the ONNX and TFLite exports. If ``False``, it returns their logits.
    """
    path = outdir / "geomodel.pt"
    print(f"\n[torchscript] Exporting to {path}")

    ts_wrapper = ExportWrapper(
        model,
        apply_sigmoid=apply_sigmoid,
        score_floor=score_floor,
        score_curve=score_curve,
        score_cap=score_cap,
    ).to(device)
    ts_wrapper.eval()

    dummy = torch.randn(1, 3, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(ts_wrapper, dummy)
    # Freezing inlines the parameters and drops training-only state (dropout,
    # unused submodules): a smaller, self-contained module.
    frozen = torch.jit.freeze(traced)
    torch.jit.save(frozen, str(path))
    _strip_torchscript_debug(path)

    activation = "scores" if apply_sigmoid else "logits of the scores"
    print(f"  Output: {activation}")

    # Reload the saved file and run the reference batch
    reloaded = torch.jit.load(str(path), map_location=device)
    with torch.no_grad():
        x = torch.from_numpy(ref_inputs).to(device)
        out = reloaded(x)
        if not apply_sigmoid:
            # compare as scores, like the other formats
            out = torch.sigmoid(out)
        exported = out.cpu().numpy().astype(np.float32)

    passed, max_diff = _validate(ref_outputs, exported, tol)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  File size: {size_mb:.1f} MB")
    return passed, max_diff


# ---------------------------------------------------------------------------
# TensorFlow / TFLite export
# ---------------------------------------------------------------------------


def _export_tf_saved_model(
    wrapper: ExportWrapper,
    ref_inputs: np.ndarray,
    ref_outputs: np.ndarray,
    outdir: Path,
    tol: float,
    device: torch.device,
) -> tuple[bool, float]:
    """Export to TensorFlow SavedModel via ONNX → tf."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401 — needed by onnx2tf sometimes
        import tensorflow as tf
        import onnx2tf
    except ImportError as e:
        print(e)
        return False, float("nan")

    onnx_path = outdir / "geomodel_tmp.onnx"
    sm_path = outdir / "saved_model"
    print(f"\n[tf] Exporting SavedModel to {sm_path}")

    # Step 1: export ONNX (FP32) as intermediate
    dummy = torch.randn(1, 3, device=device)
    wrapper.eval()
    _torch_onnx_export(wrapper, dummy, onnx_path)

    # Step 2: convert ONNX → TF SavedModel
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(sm_path),
        non_verbose=True,
    )
    onnx_path.unlink(missing_ok=True)

    # Validate on CPU to avoid CUDA handle problems in the TF runtime
    with tf.device("/CPU:0"):
        loaded = tf.saved_model.load(str(sm_path))
        infer = loaded.signatures["serving_default"]
        out = infer(tf.constant(ref_inputs))
        # the output key varies, so take the first tensor
        exported = list(out.values())[0].numpy()
    passed, max_diff = _validate(ref_outputs, exported, tol)

    return passed, max_diff


def _export_tflite(
    wrapper: ExportWrapper,
    ref_inputs: np.ndarray,
    ref_outputs: np.ndarray,
    outdir: Path,
    mode: str,
    tol: float,
    device: torch.device,
) -> tuple[bool, float]:
    """Export to TFLite.

    Args:
        mode: ``'fp32'``, ``'fp16'``, or ``'int8'``.
    """
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        import tensorflow as tf
        import onnx2tf
    except ImportError as e:
        print(e)
        return False, float("nan")

    tag = f"tflite_{mode}" if mode != "fp32" else "tflite"
    suffix = {"fp32": "", "fp16": "_fp16", "int8": "_int8"}[mode]
    path = outdir / f"geomodel{suffix}.tflite"
    print(f"\n[{tag}] Exporting to {path}")

    onnx_path = outdir / f"_tmp_{mode}.onnx"
    sm_path = outdir / f"_tmp_sm_{mode}"

    # Step 1: ONNX intermediate
    dummy = torch.randn(1, 3, device=device)
    wrapper.eval()
    _torch_onnx_export(wrapper, dummy, onnx_path)

    # Step 2: ONNX → TF SavedModel
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(sm_path),
        non_verbose=True,
    )
    onnx_path.unlink(missing_ok=True)

    # Step 3: TF SavedModel → TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_path))

    # GELU uses tf.Erf, which is not a built-in TFLite op; TF Select ops
    # (Flex delegate) let the model convert anyway.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False

    if mode == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # dynamic-range quantization needs no calibration data

    tflite_model = converter.convert()
    path.write_bytes(tflite_model)

    # Clean up intermediate SavedModel
    import shutil

    shutil.rmtree(sm_path, ignore_errors=True)

    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()

    # TFLite does not support a dynamic batch, so run one sample at a time
    exported_list = []
    for i in range(len(ref_inputs)):
        interp.resize_tensor_input(input_details[0]["index"], [1, 3])
        interp.allocate_tensors()
        interp.set_tensor(
            input_details[0]["index"], ref_inputs[i : i + 1].astype(np.float32)
        )
        interp.invoke()
        exported_list.append(interp.get_tensor(output_details[0]["index"]))
    exported = np.concatenate(exported_list, axis=0)

    extra_tol = {"fp32": 1, "fp16": 800, "int8": 2000}[mode]
    passed, max_diff = _validate(ref_outputs, exported, tol * extra_tol)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  File size: {size_mb:.1f} MB")
    return passed, max_diff


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

ALL_FORMATS = [
    "onnx",
    "onnx_fp16",
    "onnx_int8",
    "tflite",
    "tflite_fp16",
    "tflite_int8",
    "tf",
    "torchscript",
]


def convert(
    checkpoint_path: str,
    outdir: str = "exports",
    formats: list[str] | None = None,
    tol: float = 1e-4,
    device: str = "auto",
    torchscript_logits: bool = False,
) -> dict[str, tuple[bool, float]]:
    """Convert a checkpoint to the requested formats.

    Args:
        checkpoint_path: Path to a ``.pt`` checkpoint file.
        outdir: Directory for exported files.
        formats: List of format names (default: ``['onnx_fp16']``).
        tol: Base tolerance for numerical validation.
        device: ``'auto'``, ``'cuda'``, or ``'cpu'``.
        torchscript_logits: Let the TorchScript export return the logits of the
            scores instead of the scores.

    Returns:
        Dict mapping format name to a ``(passed, max_diff)`` tuple, where
        *passed* is ``True`` if the export validated within tolerance and
        *max_diff* is the maximum absolute difference versus the PyTorch
        reference (``nan`` if the export failed before validation).
    """
    if formats is None:
        formats = ["onnx_fp16"]
    if "all" in formats:
        formats = list(ALL_FORMATS)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model_config = ckpt["model_config"]

    model = model_from_config(model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: scale={model_config.get('model_scale', 1.0)}  |  "
        f"{model_config['n_species']:,} species  |  "
        f"{n_params:,} parameters"
    )

    score_floor = ckpt.get("score_floor")
    if score_floor is not None:
        score_floor = torch.as_tensor(score_floor, dtype=torch.float32)
        print(f"Score floor on {int((score_floor > 0).sum())} species")
    score_curve = ckpt.get("score_curve")
    if score_curve is not None:
        shown = {k: v for k, v in score_curve.items() if k != "f0_species"}
        if score_curve.get("f0_species") is not None:
            shown["f0_species"] = f"{len(set(score_curve['f0_species']))} distinct values"
        print(f"Score curve: {shown}")
    score_cap = ckpt.get("score_cap")
    if score_cap is not None:
        score_cap = torch.as_tensor(score_cap, dtype=torch.float32)
        print(f"Score cap on {int((score_cap < 1).sum())} species")
    wrapper = ExportWrapper(
        model, score_floor=score_floor, score_curve=score_curve, score_cap=score_cap
    ).to(dev)
    wrapper.eval()

    outpath = Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)

    # Reference inputs and PyTorch scores for validating every export
    ref_inputs = _make_reference_inputs()
    ref_outputs = _pytorch_reference(wrapper, ref_inputs, dev)
    print(
        f"Reference outputs: shape {ref_outputs.shape}, "
        f"range [{ref_outputs.min():.4f}, {ref_outputs.max():.4f}]"
    )

    # Copy the label file (one row per output) alongside exports
    n_species = model_config["n_species"]
    idx_to_species = (ckpt.get("species_vocab") or {}).get("idx_to_species") or {}
    ids = [str(idx_to_species[i]) for i in sorted(idx_to_species, key=int)] or None
    labels_src = find_labels(checkpoint_path, n_species, ids)
    if labels_src is not None:
        import shutil

        shutil.copy2(labels_src, outpath / "labels.txt")
        print(f"Copied {Path(labels_src).name} → {outpath / 'labels.txt'}")
    else:
        print(f"⚠️  No label file for these {n_species} outputs next to the checkpoint; exports/labels.txt not written")

    # Copy the model license and acceptable-use guidance alongside exports
    project_root = Path(__file__).resolve().parent
    for document_name in ("LICENSE-MODELS.md", "ACCEPTABLE_USE.md"):
        document_src = project_root / document_name
        if not document_src.exists():
            continue
        import shutil

        shutil.copy2(document_src, outpath / document_name)
        print(f"Copied {document_name} → {outpath / document_name}")

    results: dict[str, tuple[bool, float]] = {}
    dispatch = {
        "onnx": lambda: _export_onnx(
            wrapper, ref_inputs, ref_outputs, outpath, fp16=False, tol=tol, device=dev
        ),
        "onnx_fp16": lambda: _export_onnx(
            wrapper,
            ref_inputs,
            ref_outputs,
            outpath,
            fp16=True,
            tol=tol,
            device=dev,
        ),
        "onnx_int8": lambda: _export_onnx_int8(
            wrapper, ref_inputs, ref_outputs, outpath, tol=tol, device=dev
        ),
        "tflite": lambda: _export_tflite(
            wrapper, ref_inputs, ref_outputs, outpath, mode="fp32", tol=tol, device=dev
        ),
        "tflite_fp16": lambda: _export_tflite(
            wrapper, ref_inputs, ref_outputs, outpath, mode="fp16", tol=tol, device=dev
        ),
        "tflite_int8": lambda: _export_tflite(
            wrapper, ref_inputs, ref_outputs, outpath, mode="int8", tol=tol, device=dev
        ),
        "tf": lambda: _export_tf_saved_model(
            wrapper, ref_inputs, ref_outputs, outpath, tol=tol, device=dev
        ),
        "torchscript": lambda: _export_torchscript(
            model,
            ref_inputs,
            ref_outputs,
            outpath,
            tol=tol,
            device=dev,
            apply_sigmoid=not torchscript_logits,
            score_floor=score_floor,
            score_curve=score_curve,
            score_cap=score_cap,
        ),
    }

    for fmt in formats:
        if fmt not in dispatch:
            print(f"\nUnknown format: {fmt} — skipping")
            results[fmt] = False, math.nan
            continue
        try:
            results[fmt] = dispatch[fmt]()
        except Exception as e:
            print(f"  ERROR during {fmt} export: {e}")
            results[fmt] = False, math.nan

    print("\n" + "=" * 60)
    print("  Conversion Summary")
    print("=" * 60)
    for fmt, (passed, max_diff) in results.items():
        converted = not math.isnan(max_diff)
        status = "CONVERTED" if converted else "FAIL"
        if converted:
            diff_str = f"  max_diff={max_diff:.6f}"
            tol_str = "PASS" if passed else "FAIL"
        else:
            diff_str = ""
            tol_str = "FAIL"
        print(f"  {fmt:15s}  {status:10s}  {tol_str}{diff_str}")
    print("=" * 60)

    n_fail = sum(1 for passed, _ in results.values() if not passed)
    if n_fail:
        print(f"\n{n_fail} conversion(s) failed.")
    else:
        print(f"\nAll {len(results)} conversion(s) passed.")
    print(f"Output directory: {outpath}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Export BirdNET Geomodel to portable inference formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available formats: {', '.join(ALL_FORMATS)}, all",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="release checkpoint (package.py)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="exports",
        help="Output directory (default: exports)",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=ALL_FORMATS + ["all"],
        default=["onnx_fp16"],
        help="Formats to export (default: onnx_fp16). Use 'all' for everything.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Base tolerance for numerical validation (default: 1e-4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for PyTorch model (default: auto)",
    )
    parser.add_argument(
        "--torchscript-logits",
        action="store_true",
        help="TorchScript export returns the logits of the scores instead of the scores",
    )
    args = parser.parse_args()

    results = convert(
        checkpoint_path=args.checkpoint,
        outdir=args.outdir,
        formats=args.formats,
        tol=args.tol,
        device=args.device,
        torchscript_logits=args.torchscript_logits,
    )

    sys.exit(0 if all(ok for ok, _ in results.values()) else 1)


if __name__ == "__main__":
    main()
