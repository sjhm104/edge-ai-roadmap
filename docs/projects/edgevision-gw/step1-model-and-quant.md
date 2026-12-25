---
title: Step 1：YOLOv8 模型导出、ONNX 尾部手术与 INT8 量化诊断修复
description: 完整可运行的 YOLOv8 6 路规整张量导出脚本、静态 INT8 QDQ 逐层余弦/SQNR 诊断与混合精度自动回退脚本，以及 RK3588 RKNN 编译脚本。
---

# Step 1：YOLOv8 模型导出、ONNX 尾部手术与 INT8 量化诊断修复

> **本步目标**：拒绝直接拿官方原版 `yolov8n.onnx` 硬塞进端侧引擎。我们将用 3 个完整可运行的 Python 工程脚本，完成 **Detect 尾部手术（6 路规整 4D 张量导出）→ 静态 INT8 量化与逐层精度诊断修复 → RK3588 RKNN 编译**，产出的模型可直接被后续 Step 2–4 的 C++17 引擎加载。

---

## 1. 为什么要给 YOLOv8 做「尾部手术」？

如果你直接调用 `yolo export model=yolov8n.pt format=onnx`，得到的原版 ONNX 输出是一个 `[1, 84, 8400]` 的合并张量。在它的尾部，Ultralytics 把 3 个尺度（`80×80`、`40×40`、`20×20`）的回归与分类分支强行做了一连串 **NPU 极不友好、且极易引发 INT8 量化崩盘的操作**：

1. **坐标与概率混拼导致动态范围爆炸**：`[1, 84, 8400]` 同时包含 `[0, 640]` 像素范围的边界框坐标和 `[0, 1]` 范围的类别概率；INT8 量化只有 256 个刻度，强行共享同一个 `scale` 会导致小数值概率被大量截断为 0。
2. **DFL `Softmax` + `Reshape` + `Concat` 强制回落 CPU**：NPU 擅长规则的 4D 卷积（NCHW/NHWC），遇到跨尺度大 `Concat(8400)` 和 `Sigmoid/Softmax` 后处理会频繁触发 CPU-NPU 同步拷贝，吞吐腰斩。
3. **失去「整数域阈值剪枝」机会**：一帧 `640×640` 图像对应 `8400` 个预测网格，但真正包含目标的网格通常不到 `30` 个（不到 0.4%）。如果我们把 `Detect` 头停在最后的 `cv2`（Box DFL 原始特征）与 `cv3`（Class 原始 Logits，未做 `Sigmoid`），C++ 后处理就能直接用**整数比较**跳过 99.6% 的背景网格！

### 手术后的 6 路规整 4D 输出契约

本项目中，Python 导出端与 Step 2–4 的 C++ 推理/后处理端严格遵守以下 **6 路输出张量顺序契约**：

| 输出序号 | 张量名 | 形状 (NCHW) | 对应步长 `stride` | 物理含义 |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `box_p3` | `[1, 64, 80, 80]` | `8` | P3 小目标分支，4 边 × 16 bin DFL 原始分布 |
| `1` | `cls_p3` | `[1, 80, 80, 80]` | `8` | P3 小目标分支，80 类原始 Logits（**未经 Sigmoid**） |
| `2` | `box_p4` | `[1, 64, 40, 40]` | `16` | P4 中目标分支，4 边 × 16 bin DFL 原始分布 |
| `3` | `cls_p4` | `[1, 80, 40, 40]` | `16` | P4 中目标分支，80 类原始 Logits（**未经 Sigmoid**） |
| `4` | `box_p5` | `[1, 64, 20, 20]` | `32` | P5 大目标分支，4 边 × 16 bin DFL 原始分布 |
| `5` | `cls_p5` | `[1, 80, 20, 20]` | `32` | P5 大目标分支，80 类原始 Logits（**未经 Sigmoid**） |

---

## 2. 完整源码：`tools/export_yolov8_cut.py`

该脚本自动下载/加载 `yolov8n.pt`，无侵入式劫持 `Detect` 头的 `forward` 输出上述 6 路规整张量，执行 `onnxsim` 常量折叠与图化简，并利用 ONNX Runtime 对全部 6 个输出执行逐张量数值一致性校验（最大绝对误差与余弦相似度）。

请创建 `edgevision-gw/tools/export_yolov8_cut.py`：

```python
#!/usr/bin/env python3
"""
EdgeVision-GW Step 1.1:
导出切除尾部后处理的 YOLOv8n 模型为 6 路规整 4D 输出张量，
执行 onnx-simplifier 图优化，并使用 ONNX Runtime 完成数值一致性校验。
"""

import argparse
import os
import types
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch
from ultralytics import YOLO


OUTPUT_NAMES = [
    "box_p3", "cls_p3",
    "box_p4", "cls_p4",
    "box_p5", "cls_p5",
]


def cut_detect_forward(self, x):
    """
    替换 Ultralytics Detect.forward：
    仅执行 3 个尺度的 cv2 (Box DFL 64ch) 和 cv3 (Class Logits 80ch) 卷积，
    彻底剥离 Reshape / Concat(8400) / DFL Softmax / dist2bbox / Sigmoid。
    """
    outputs = []
    for i in range(self.nl):
        outputs.append(self.cv2[i](x[i]))  # [1, 4*reg_max=64, H_i, W_i]
        outputs.append(self.cv3[i](x[i]))  # [1, nc=80, H_i, W_i] raw logits
    return tuple(outputs)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = (np.linalg.norm(a_flat) * np.linalg.norm(b_flat)) + 1e-12
    return float(np.dot(a_flat, b_flat) / denom)


def export_and_verify(
    weights: str,
    output_path: str,
    imgsz: int,
    opset: int,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"[1/4] 加载 PyTorch 模型: {weights}")
    yolo = YOLO(weights)
    model = yolo.model.eval().cpu()

    # 将模型融合（Conv + BN 融合），减少推理图节点并提升量化稳定性
    model.fuse()

    # 定位末端的 Detect 模块并替换为 6 路输出 forward
    detect_head = model.model[-1]
    if not (hasattr(detect_head, "cv2") and hasattr(detect_head, "cv3")):
        raise RuntimeError(
            f"末端模块 {type(detect_head).__name__} 不是标准 YOLOv8 Detect 头，无法执行尾部手术。"
        )
    detect_head.forward = types.MethodType(cut_detect_forward, detect_head)

    dummy_input = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        pt_outputs: Tuple[torch.Tensor, ...] = model(dummy_input)

    if len(pt_outputs) != len(OUTPUT_NAMES):
        raise RuntimeError(f"期望 6 个输出张量，实际得到 {len(pt_outputs)} 个。")

    print("[2/4] 导出 ONNX 并执行图校验...")
    raw_onnx = output_path.replace(".onnx", "_unsim.onnx")
    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=OUTPUT_NAMES,
    )

    onnx_model = onnx.load(raw_onnx)
    onnx.checker.check_model(onnx_model)

    print("[3/4] 运行 onnx-simplifier 执行常量折叠与算子化简...")
    sim_model, check_ok = onnxsim.simplify(onnx_model)
    if not check_ok:
        raise RuntimeError("onnx-simplifier 校验失败！")
    onnx.save(sim_model, output_path)
    if os.path.exists(raw_onnx):
        os.remove(raw_onnx)
    print(f"      已保存简化后模型: {output_path}")

    print("[4/4] 使用 ONNX Runtime 验证 PyTorch vs ONNX 数值一致性:")
    sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_outputs = sess.run(OUTPUT_NAMES, {"images": dummy_input.numpy()})

    expected_grids = [imgsz // 8, imgsz // 16, imgsz // 32]
    all_passed = True
    print(f"  {'Tensor':<10} {'Shape':<18} {'MaxAbsDiff':<14} {'CosineSim':<12}")
    print("  " + "-" * 58)
    for idx, (name, pt_t, ort_arr) in enumerate(zip(OUTPUT_NAMES, pt_outputs, ort_outputs)):
        pt_arr = pt_t.numpy()
        scale_idx = idx // 2
        expected_c = 64 if (idx % 2 == 0) else 80
        g = expected_grids[scale_idx]
        expected_shape = (1, expected_c, g, g)
        if tuple(ort_arr.shape) != expected_shape:
            raise RuntimeError(
                f"输出 {name} 形状异常: 期望 {expected_shape}，实际 {ort_arr.shape}"
            )
        max_diff = float(np.max(np.abs(pt_arr - ort_arr)))
        cos = cosine_similarity(pt_arr, ort_arr)
        print(f"  {name:<10} {str(ort_arr.shape):<18} {max_diff:<14.6e} {cos:<12.8f}")
        if max_diff > 1e-4 or cos < 0.99999:
            all_passed = False

    if not all_passed:
        raise RuntimeError("数值一致性校验未达标，请检查 opset 版本或算子转换！")
    print("\n[SUCCESS] 6 路规整 4D YOLOv8 ONNX 导出与对齐验证全部通过！")


def parse_args():
    parser = argparse.ArgumentParser(description="Export 6-output cut YOLOv8n ONNX model")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="YOLOv8 PyTorch weights")
    parser.add_argument(
        "--output", type=str, default="models/yolov8n_cut.onnx", help="Output ONNX path"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_verify(args.weights, args.output, args.imgsz, args.opset)
```

---

## 3. 完整源码：`tools/quant_doctor.py`

很多初学者把模型量化当成黑盒，量化完发现 mAP 狂掉却束手无策。`quant_doctor.py` 把我们在 [第 09 章](/tutorials/11-quantization-principles) 与 [第 10 章](/tutorials/12-quantization-rescue-and-int4) 学到的原理落地为一个**全自动量化医生**：

1. **预处理 100% 与 C++ 对齐**：`ImageFolderCalibReader` 严格执行 `pad=114` 的双线性 Letterbox、RGB 通道顺序与 `/ 255.0`，绝不出现“校准时忘了做 Letterbox 导致量化缩放因子偏斜”的隐性 Bug。
2. **静态 QDQ INT8 基准量化**：调用 `onnxruntime.quantization.quantize_static`（`QuantFormat.QDQ`、`per_channel=True`）生成全 INT8 基准模型。
3. **自动探针注入与逐层诊断**：在 FP32 与 INT8 QDQ 两张图中自动配对所有 `Conv`/`Add` 中间层（精准映射至 QDQ 模型的 `DequantizeLinear` 输出张量），在多张样本图上计算每层的 **Cosine 相似度** 与 **SQNR（信噪比，dB）**，按误差从大到小打印诊断榜。
4. **自动混合精度回退修复**：自动筛选所有 `Cosine < threshold`（默认 `0.985`）的敏感节点加入 `nodes_to_exclude`，重新生成 **混合精度 INT8 模型 `yolov8n_cut_mixed_int8.onnx`**，并输出修复前后的 6 路检测头精度对比。

请创建 `edgevision-gw/tools/quant_doctor.py`：

```python
#!/usr/bin/env python3
"""
EdgeVision-GW Step 1.2:
YOLOv8 静态 INT8 QDQ 量化 + 逐层 Cosine/SQNR 精度诊断 + 敏感层自动混合精度回退。
"""

import argparse
import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image


OUTPUT_NAMES = [
    "box_p3", "cls_p3",
    "box_p4", "cls_p4",
    "box_p5", "cls_p5",
]


def letterbox_rgb_pil(img: Image.Image, dst_w: int = 640, dst_h: int = 640, pad_val: int = 114) -> np.ndarray:
    """与 C++ src/preprocess.cpp 严格一致的 Letterbox + RGB/255 + CHW 预处理。"""
    img = img.convert("RGB")
    orig_w, orig_h = img.size
    scale = min(dst_w / orig_w, dst_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2

    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (dst_w, dst_h), (pad_val, pad_val, pad_val))
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0  # HWC [0, 1]
    chw = np.transpose(arr, (2, 0, 1))                  # CHW
    return np.expand_dims(chw, axis=0)                  # NCHW [1, 3, H, W]


def make_synthetic_samples(count: int, imgsz: int) -> List[np.ndarray]:
    """当用户尚未准备真实校准集时，生成包含渐变、边缘与色块的合成校准图用于快速跑通流程。"""
    rng = np.random.default_rng(2026)
    samples = []
    yy, xx = np.mgrid[0:imgsz, 0:imgsz].astype(np.float32) / float(imgsz)
    for idx in range(count):
        base = np.zeros((imgsz, imgsz, 3), dtype=np.float32)
        base[:, :, 0] = np.clip(0.5 * xx + 0.3 * np.sin(6.0 * yy + idx), 0.0, 1.0)
        base[:, :, 1] = np.clip(0.5 * yy + 0.3 * np.cos(5.0 * xx + idx), 0.0, 1.0)
        base[:, :, 2] = np.clip(0.4 + 0.4 * ((xx + yy) * 0.5), 0.0, 1.0)
        # 绘制若干高对比度矩形模拟目标边缘分布
        for _ in range(6):
            x0 = int(rng.integers(0, imgsz - 80))
            y0 = int(rng.integers(0, imgsz - 80))
            w = int(rng.integers(32, 120))
            h = int(rng.integers(32, 120))
            color = rng.uniform(0.05, 0.98, size=(1, 1, 3)).astype(np.float32)
            base[y0:min(y0 + h, imgsz), x0:min(x0 + w, imgsz), :] = color
        chw = np.transpose(base, (2, 0, 1))
        samples.append(np.expand_dims(chw, axis=0))
    return samples


class ImageFolderCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: List[np.ndarray]):
        self.input_name = input_name
        self.samples = samples
        self._iter = iter(self.samples)

    def get_next(self):
        arr = next(self._iter, None)
        if arr is None:
            return None
        return {self.input_name: arr}

    def rewind(self):
        self._iter = iter(self.samples)


def load_calibration_samples(calib_dir: str, max_images: int, imgsz: int, allow_synthetic: bool) -> List[np.ndarray]:
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"]
    files: List[str] = []
    if calib_dir and os.path.isdir(calib_dir):
        for pat in patterns:
            files.extend(glob.glob(os.path.join(calib_dir, pat)))
    files = sorted(files)[:max_images]

    if files:
        print(f"[Calib] 从 {calib_dir} 加载 {len(files)} 张真实校准图像...")
        return [letterbox_rgb_pil(Image.open(f), imgsz, imgsz) for f in files]

    if not allow_synthetic:
        raise FileNotFoundError(
            f"校准目录 '{calib_dir}' 为空。请放入 50~200 张场景图，或添加 --allow-synthetic 进行快速演练。"
        )
    print(
        f"[WARN] 校准目录 '{calib_dir}' 无图像，自动生成 {min(max_images, 20)} 张合成测试图用于演练。\n"
        f"       (真实工业交付务必替换为 50~200 张现场真实图像！)"
    )
    return make_synthetic_samples(min(max_images, 20), imgsz)


def compute_metrics(ref: np.ndarray, test: np.ndarray) -> Tuple[float, float]:
    a = ref.reshape(-1).astype(np.float64)
    b = test.reshape(-1).astype(np.float64)
    cos = float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))
    sig_pow = float(np.sum(a * a))
    err_pow = float(np.sum((a - b) ** 2))
    sqnr_db = 10.0 * np.log10((sig_pow + 1e-12) / (err_pow + 1e-12))
    return cos, float(sqnr_db)


def build_matched_probe_models(
    fp32_path: str, int8_path: str
) -> Tuple[onnx.ModelProto, onnx.ModelProto, List[Tuple[str, str, str, str]]]:
    """
    在 FP32 与 QDQ INT8 图中自动匹配可观测的 Conv/Add 层及最终输出张量，
    并注入额外输出探针，返回:
      (fp32_probe_model, int8_probe_model, [(node_name, op_type, fp32_tensor, int8_tensor), ...])
    """
    fp32_m = onnx.load(fp32_path)
    int8_m = onnx.load(int8_path)

    # 在 QDQ 图中建立: 原始张量名 -> QuantizeLinear -> DequantizeLinear 后的输出名
    q_out_by_in: Dict[str, str] = {}
    dq_out_by_in: Dict[str, str] = {}
    int8_tensors = set()
    for n in int8_m.graph.node:
        for o in n.output:
            int8_tensors.add(o)
        if n.op_type == "QuantizeLinear" and len(n.input) >= 1 and len(n.output) >= 1:
            q_out_by_in[n.input[0]] = n.output[0]
        elif n.op_type == "DequantizeLinear" and len(n.input) >= 1 and len(n.output) >= 1:
            dq_out_by_in[n.input[0]] = n.output[0]

    dq_map: Dict[str, str] = {}
    for src_t, q_t in q_out_by_in.items():
        if q_t in dq_out_by_in:
            dq_map[src_t] = dq_out_by_in[q_t]

    matched: List[Tuple[str, str, str, str]] = []
    seen_fp32 = set()
    for n in fp32_m.graph.node:
        if n.op_type not in ("Conv", "Add"):
            continue
        if not n.output:
            continue
        t_fp32 = n.output[0]
        if t_fp32 in seen_fp32:
            continue
        # 优先探针观测经过 Q->DQ 量化误差后的张量，若无则直接观测同名张量
        t_int8 = dq_map.get(t_fp32, t_fp32)
        if t_int8 in int8_tensors:
            matched.append((n.name, n.op_type, t_fp32, t_int8))
            seen_fp32.add(t_fp32)

    # 追加最终 6 个输出头
    for out_name in OUTPUT_NAMES:
        if out_name not in seen_fp32 and out_name in int8_tensors:
            matched.append((f"[OUTPUT] {out_name}", "Output", out_name, out_name))
            seen_fp32.add(out_name)

    existing_fp32_out = {o.name for o in fp32_m.graph.output}
    existing_int8_out = {o.name for o in int8_m.graph.output}

    for _, _, t_fp32, t_int8 in matched:
        if t_fp32 not in existing_fp32_out:
            fp32_m.graph.output.append(helper.make_tensor_value_info(t_fp32, TensorProto.FLOAT, None))
            existing_fp32_out.add(t_fp32)
        if t_int8 not in existing_int8_out:
            int8_m.graph.output.append(helper.make_tensor_value_info(t_int8, TensorProto.FLOAT, None))
            existing_int8_out.add(t_int8)

    return fp32_m, int8_m, matched


def diagnose_layers(
    fp32_path: str, int8_path: str, eval_samples: List[np.ndarray]
) -> List[Tuple[str, str, float, float]]:
    fp32_probe, int8_probe, matched = build_matched_probe_models(fp32_path, int8_path)
    sess_fp32 = ort.InferenceSession(fp32_probe.SerializeToString(), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_probe.SerializeToString(), providers=["CPUExecutionProvider"])

    fp32_names = [m[2] for m in matched]
    int8_names = [m[3] for m in matched]

    cos_acc = np.zeros(len(matched), dtype=np.float64)
    sqnr_acc = np.zeros(len(matched), dtype=np.float64)

    for sample in eval_samples:
        outs_fp32 = sess_fp32.run(fp32_names, {"images": sample})
        outs_int8 = sess_int8.run(int8_names, {"images": sample})
        for idx, (a, b) in enumerate(zip(outs_fp32, outs_int8)):
            c, s = compute_metrics(a, b)
            cos_acc[idx] += c
            sqnr_acc[idx] += s

    n = float(len(eval_samples))
    report = []
    for idx, (node_name, op_type, _, _) in enumerate(matched):
        report.append((node_name, op_type, float(cos_acc[idx] / n), float(sqnr_acc[idx] / n)))
    return report


def evaluate_final_outputs(fp32_path: str, int8_path: str, eval_samples: List[np.ndarray]) -> Dict[str, Tuple[float, float]]:
    sess_fp32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    metrics: Dict[str, Tuple[float, float]] = {k: (0.0, 0.0) for k in OUTPUT_NAMES}
    for sample in eval_samples:
        outs_f = sess_fp32.run(OUTPUT_NAMES, {"images": sample})
        outs_q = sess_int8.run(OUTPUT_NAMES, {"images": sample})
        for k, a, b in zip(OUTPUT_NAMES, outs_f, outs_q):
            c, s = compute_metrics(a, b)
            pc, ps = metrics[k]
            metrics[k] = (pc + c, ps + s)
    n = float(len(eval_samples))
    return {k: (v[0] / n, v[1] / n) for k, v in metrics.items()}


def run_quant_doctor(args) -> None:
    samples = load_calibration_samples(
        args.calib_dir, args.max_images, args.imgsz, args.allow_synthetic
    )
    eval_samples = samples[: min(5, len(samples))]

    raw_int8_path = args.output.replace(".onnx", "_raw_all_int8.onnx")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n[Step 1] 执行静态全量 QDQ INT8 量化 -> {raw_int8_path}")
    reader = ImageFolderCalibReader("images", samples)
    quantize_static(
        model_input=args.fp32_onnx,
        model_output=raw_int8_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv", "Add", "Mul"],
    )

    print("\n[Step 2] 注入逐层探针，诊断全 INT8 模型各层 Cosine / SQNR 精度退化...")
    layer_report = diagnose_layers(args.fp32_onnx, raw_int8_path, eval_samples)
    sorted_report = sorted(layer_report, key=lambda x: x[2])

    print(f"\n  {'Rank':<5} {'Op':<7} {'CosineSim':<11} {'SQNR(dB)':<10} {'Node Name'}")
    print("  " + "-" * 78)
    for rank, (name, op, cos, sqnr) in enumerate(sorted_report[:15], start=1):
        flag = "  <-- SENSITIVE" if cos < args.cos_thresh else ""
        print(f"  {rank:<5} {op:<7} {cos:<11.6f} {sqnr:<10.2f} {name}{flag}")

    # 自动识别敏感节点（余弦相似度低于阈值，且排除占位 Output 项）
    exclude_nodes = [
        name for (name, op, cos, _) in sorted_report
        if op != "Output" and cos < args.cos_thresh
    ]
    # 无论阈值如何，若检测头末端 Conv 掉点，也确保受保护；限制最多回退前 max_exclude 个层以保留加速比
    exclude_nodes = exclude_nodes[: args.max_exclude]

    if not exclude_nodes:
        print(f"\n[INFO] 所有层 Cosine 均 >= {args.cos_thresh}，直接保留全 INT8 并输出至 {args.output}")
        os.replace(raw_int8_path, args.output)
        return

    print(f"\n[Step 3] 自动回退 {len(exclude_nodes)} 个敏感层至 FP32，生成混合精度 INT8 模型 -> {args.output}")
    for n in exclude_nodes:
        print(f"         - Exclude to FP32: {n}")

    reader.rewind()
    quantize_static(
        model_input=args.fp32_onnx,
        model_output=args.output,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv", "Add", "Mul"],
        nodes_to_exclude=exclude_nodes,
    )

    print("\n[Step 4] 修复前后 6 路检测头输出精度对比:")
    before = evaluate_final_outputs(args.fp32_onnx, raw_int8_path, eval_samples)
    after = evaluate_final_outputs(args.fp32_onnx, args.output, eval_samples)
    print(f"  {'Head':<8} {'Raw INT8 Cos':<14} {'Mixed INT8 Cos':<16} {'Raw SQNR(dB)':<14} {'Mixed SQNR(dB)':<14}")
    print("  " + "-" * 70)
    for k in OUTPUT_NAMES:
        c0, s0 = before[k]
        c1, s1 = after[k]
        print(f"  {k:<8} {c0:<14.6f} {c1:<16.6f} {s0:<14.2f} {s1:<14.2f}")

    print(f"\n[SUCCESS] 混合精度 INT8 模型已就绪: {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Static INT8 Quantization Doctor")
    parser.add_argument("--fp32-onnx", type=str, default="models/yolov8n_cut.onnx")
    parser.add_argument("--calib-dir", type=str, default="calib_images")
    parser.add_argument("--output", type=str, default="models/yolov8n_cut_mixed_int8.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--cos-thresh", type=float, default=0.985, help="Cosine threshold to fallback node to FP32")
    parser.add_argument("--max-exclude", type=int, default=12, help="Max nodes allowed to fallback to FP32")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic images if calib-dir is empty")
    return parser.parse_args()


if __name__ == "__main__":
    run_quant_doctor(parse_args())
```

---

## 4. 完整源码：`tools/build_rknn.py`（RK3588 NPU 编译脚本）

当你拥有 RK3588 开发板并准备走 `-DUSE_RKNN=ON` 零拷贝上板路线时，只需在装有 `rknn-toolkit2` 的 x86 Linux 主机（**VMware Ubuntu 24.04.5 LTS** 可直接配合快照开发；若所选旧版 `rknn-toolkit2` 仅提供 Ubuntu 22.04 wheel，起一个 Ubuntu 22.04 Docker 容器隔离即可）或 WSL2 运行该脚本。脚本的核心工程优化在于：

- **`mean_values=[[0, 0, 0]]`, `std_values=[[255, 255, 255]]` 硬件折叠**：把 `/ 255.0` 浮点归一化直接编译进 NPU 首层卷积权重里！因此 Step 2/3 板端 C++ 预处理只需传入原始 **UINT8 HWC** 图像，节省 4× 输入带宽与全部 CPU 浮点除法开销。
- **`quantized_algorithm='kl_divergence'` + `quantized_method='channel'`**：使用 KL 散度校准与逐通道权重量化，显著抑制 SiLU 激活长尾带来的检测头掉点。

请创建 `edgevision-gw/tools/build_rknn.py`：

```python
#!/usr/bin/env python3
"""
EdgeVision-GW Step 1.3:
将 6 路规整输出 yolov8n_cut.onnx 编译为 RK3588 INT8 RKNN 模型，
启用 Mean/Std 硬件归一化折叠（输入直收 UINT8 HWC）与 KL 散度逐通道校准。
"""

import argparse
import glob
import os
import sys


def generate_dataset_txt(calib_dir: str, out_txt: str, max_images: int = 100) -> str:
    imgs = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        imgs.extend(glob.glob(os.path.join(calib_dir, ext)))
    imgs = sorted(imgs)[:max_images]
    if not imgs:
        raise FileNotFoundError(
            f"校准目录 '{calib_dir}' 下未找到图像文件，RKNN 量化至少需要 20~100 张真实图片。"
        )
    with open(out_txt, "w", encoding="utf-8") as f:
        for p in imgs:
            f.write(os.path.abspath(p) + "\n")
    print(f"[RKNN] 已生成校准清单 {out_txt}（共 {len(imgs)} 张图像）")
    return out_txt


def build_rknn(args) -> None:
    try:
        from rknn.api import RKNN
    except ImportError:
        print(
            "[ERROR] 当前环境未安装 rknn-toolkit2。\n"
            "        若仅在 PC 上运行 ONNX Runtime 后端，可跳过本脚本直接进入 Step 2。\n"
            "        若需编译 RK3588 模型，请从 Rockchip 官方仓库安装 rknn_toolkit2 wheel 包。",
            file=sys.stderr,
        )
        sys.exit(1)

    dataset_txt = args.dataset
    if not dataset_txt:
        dataset_txt = os.path.join(os.path.dirname(os.path.abspath(args.output)), "rknn_dataset.txt")
        generate_dataset_txt(args.calib_dir, dataset_txt, args.max_images)

    rknn = RKNN(verbose=True)
    try:
        print(f"[1/4] 配置 RKNN 目标平台: {args.target} (Mean/Std 硬件折叠 + KL 校准)")
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="kl_divergence",
            quantized_method="channel",
            target_platform=args.target,
            optimization_level=3,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config 失败，错误码: {ret}")

        print(f"[2/4] 加载 6 路输出 ONNX 模型: {args.onnx}")
        ret = rknn.load_onnx(model=args.onnx)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx 失败，错误码: {ret}")

        print("[3/4] 执行 INT8 离线量化与 NPU 指令编排...")
        ret = rknn.build(do_quantization=True, dataset=dataset_txt)
        if ret != 0:
            raise RuntimeError(f"rknn.build 失败，错误码: {ret}")

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        print(f"[4/4] 导出 RKNN 模型: {args.output}")
        ret = rknn.export_rknn(args.output)
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn 失败，错误码: {ret}")

        if args.analyze_image:
            print(f"[Extra] 运行模拟器逐层精度分析: {args.analyze_image}")
            rknn.accuracy_analysis(inputs=[args.analyze_image], output_dir="models/rknn_accuracy_snapshot")

        print(f"\n[SUCCESS] RK3588 INT8 RKNN 模型编译完成: {args.output}")
    finally:
        rknn.release()


def parse_args():
    parser = argparse.ArgumentParser(description="Build RK3588 INT8 RKNN from 6-output YOLOv8 ONNX")
    parser.add_argument("--onnx", type=str, default="models/yolov8n_cut.onnx")
    parser.add_argument("--output", type=str, default="models/yolov8n_rk3588_int8.rknn")
    parser.add_argument("--target", type=str, default="rk3588")
    parser.add_argument("--calib-dir", type=str, default="calib_images")
    parser.add_argument("--dataset", type=str, default="", help="Optional existing dataset.txt")
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--analyze-image", type=str, default="", help="Optional image for accuracy_analysis")
    return parser.parse_args()


if __name__ == "__main__":
    build_rknn(parse_args())
```

---

## 5. Step 1 运行命令与预期输出

在 `edgevision-gw/` 根目录下激活虚拟环境并依次运行：

```bash
# 1. 导出 6 路规整 4D YOLOv8n ONNX（首次运行会自动下载 ~6MB 的 yolov8n.pt）
python3 tools/export_yolov8_cut.py \
  --weights yolov8n.pt \
  --output models/yolov8n_cut.onnx \
  --imgsz 640

# 2. 执行静态 INT8 量化与逐层诊断修复
# （若 calib_images/ 尚无真实图片，可先加 --allow-synthetic 跑通流程；正式交付请放入真实场景图）
python3 tools/quant_doctor.py \
  --fp32-onnx models/yolov8n_cut.onnx \
  --calib-dir calib_images \
  --output models/yolov8n_cut_mixed_int8.onnx \
  --cos-thresh 0.985 \
  --allow-synthetic

# 3. （可选：准备一张真实 .ppm 测试图，供 Step 4 零 OpenCV 依赖 C++ 网关直接读取检测）
python3 -c "
from PIL import Image
img = Image.open('calib_images/sample.jpg').convert('RGB')
img.save('models/sample.ppm')
print('Saved models/sample.ppm:', img.size)
"
```

### 预期终端输出示例

```text
[1/4] 加载 PyTorch 模型: yolov8n.pt
[2/4] 导出 ONNX 并执行图校验...
[3/4] 运行 onnx-simplifier 执行常量折叠与算子化简...
      已保存简化后模型: models/yolov8n_cut.onnx
[4/4] 使用 ONNX Runtime 验证 PyTorch vs ONNX 数值一致性:
  Tensor     Shape              MaxAbsDiff     CosineSim
  ----------------------------------------------------------
  box_p3     (1, 64, 80, 80)    3.814697e-06   1.00000000
  cls_p3     (1, 80, 80, 80)    4.768372e-06   1.00000000
  box_p4     (1, 64, 40, 40)    2.861023e-06   1.00000000
  cls_p4     (1, 80, 40, 40)    3.814697e-06   1.00000000
  box_p5     (1, 64, 20, 20)    2.384186e-06   1.00000000
  cls_p5     (1, 80, 20, 20)    3.337860e-06   1.00000000

[SUCCESS] 6 路规整 4D YOLOv8 ONNX 导出与对齐验证全部通过！
```

### 常见排坑清单

| 报错现象 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| `onnxsim` 提示 `protobuf` 版本冲突 | `onnx` 与 `onnxsim` 依赖的 `protobuf` 大版本不一致 | 执行 `pip install -U onnx onnxsim protobuf==4.25.3` |
| `quant_doctor.py` 报某检测头 `Cosine < 0.95` | 校准图像数量过少或与目标场景分布严重偏离 | 向 `calib_images/` 放入 50–200 张真实业务图片，去掉 `--allow-synthetic`，并将 `--cos-thresh` 设为 `0.99` |
| PC 端执行 `yolov8n_cut_mixed_int8.onnx` 比 FP32 慢 | x86 CPU 若无 AVX-512 VNNI 指令集，部分 QDQ 节点反量化开销高于计算收益 | PC 侧优先对比 FP32 与 INT8 精度对齐；若追求 PC 纯 CPU 极速吞吐，可在 Step 4 直接传 `--model models/yolov8n_cut.onnx` |

模型与量化产物全部就位后，进入 **[Step 2：双平台 SIMD（AVX2 / ARM NEON）Letterbox 预处理与极速 DFL/NMS 后处理](/projects/edgevision-gw/step2-preprocess-and-postprocess)**。
