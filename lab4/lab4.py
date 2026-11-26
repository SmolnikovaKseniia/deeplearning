"""ЛР4: експорт в ONNX, статична квантизація INT8, якість, потензорні ваги, затримка.

Запуск: uv run python lab4.py --data path/to/intel
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import PIL
import sklearn
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static, quant_pre_process,
)
from PIL import Image
from torchvision import transforms as T

import formulas as F

HERE = Path(__file__).resolve().parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BATCH, WARMUP, RUNS, ROUNDS = 64, 20, 100, 3
LAB3_TEST_F1 = 0.8892  # macro-F1 моделі на test у ЛР3

# Контрольні числа з умови
SPLIT_CONTROL = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
CALIB_CONTROL = {"n": 200, "sum": 1_921_470, "classes": {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27}}

FP32, PREP, INT8, PTENSOR = (HERE / f for f in ("lab4_fp32.onnx", "lab4_fp32_prep.onnx", "lab4_int8.onnx", "lab4_int8_per_tensor.onnx"))


def fail(text):
    sys.exit(f"помилка: {text}")


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


# Модель і дані

def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != CLASSES:
        fail(f"порядок класів {ckpt['classes']} не збігається з ЛР3")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), int(ckpt["img_size"]), f"{ckpt['regime']}, зерно {ckpt['seed']}"


def read_rows(split_path):
    import csv
    with open(split_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_split(rows):
    out = {}
    for part, (n, total) in SPLIT_CONTROL.items():
        names = [r["file"] for r in rows if r["part"] == part]
        got = (len(names), sum(int(Path(x).stem) for x in names))
        out[part] = {"n": got[0], "sum": got[1], "ok": got == (n, total)}
        if got != (n, total):
            fail(f"поділ {part}: {got}, очікується {(n, total)}; виправте ЛР3")
    return out


def calibration_rows(rows):
    """200 з 1200 рядків train: відсортувати за іменем файлу, idx = default_rng(0).permutation(1200)[:200]."""
    train = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["file"])
    idx = np.random.default_rng(0).permutation(len(train))[:200]
    chosen = [train[i] for i in idx]
    got = {"n": len(chosen), "sum": sum(int(Path(r["file"]).stem) for r in chosen), "classes": {c: sum(r["label"] == c for r in chosen) for c in CLASSES}}
    got["ok"] = (got["n"], got["sum"], got["classes"]) == (CALIB_CONTROL["n"], CALIB_CONTROL["sum"], CALIB_CONTROL["classes"])
    if not got["ok"]:
        fail(f"калібрувальна вибірка {got} не збігається з контрольною {CALIB_CONTROL}")
    return chosen, got


def load_images(rows, data, size):
    """Перетворення як для test у ЛР3: Resize -> ToTensor -> Normalize; повертає float32 (N, 3, H, W)."""
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    out = np.empty((len(rows), 3, size, size), dtype=np.float32)
    for i, r in enumerate(rows):
        folder = "seg_train" if r["part"] == "train" else "seg_test"
        path = Path(data) / folder / folder / r["label"] / r["file"]
        if not path.exists():
            fail(f"немає файлу {path}")
        out[i] = tf(Image.open(path).convert("RGB")).numpy()
    return out


# ONNX

def export(model, size, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model, torch.zeros(1, 3, size, size), str(path), dynamo=False, opset_version=17,
            input_names=["input"], output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_logits(sess, x):
    return np.concatenate([sess.run(None, {"input": x[i:i + BATCH]})[0] for i in range(0, len(x), BATCH)])


def torch_logits(model, x):
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i + BATCH])).numpy() for i in range(0, len(x), BATCH)])


class Reader(CalibrationDataReader):
    """Калібрувальні зображення по одному, 1 x 3 x H x W."""

    def __init__(self, x):
        self.it = iter(x)

    def get_next(self):
        img = next(self.it, None)
        return None if img is None else {"input": img[None]}


def quantize(calib, per_channel, out_path):
    quantize_static(
        str(PREP), str(out_path), Reader(calib), quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=per_channel, calibrate_method=CalibrationMethod.MinMax,
    )


def initializers(path):
    g = onnx.load(str(path)).graph
    return g, {i.name: numpy_helper.to_array(i) for i in g.initializer}


# Перевірки формул на справжньому графі

def check_scales(calib):
    """Масштаб ваг s_c = alpha_c / 127 і параметри вхідної активації з діапазону калібрування."""
    g_fp, init_fp = initializers(PREP)
    _, init_q = initializers(INT8)
    total = match = degenerate = 0
    for node in g_fp.node:
        if node.op_type != "Conv":
            continue
        name = node.input[1]
        alpha = F.channel_ranges(init_fp[name])
        scale = init_q[name + "_scale"]
        ok = np.abs(scale / F.weight_scale(alpha) - 1) < 1e-4
        live = alpha > 1e-6  # у каналах з alpha ~ 1e-14 рантайм підіймає нижню межу діапазону
        total, match, degenerate = total + len(alpha), match + int(ok[live].sum()), degenerate + int((~live).sum())
    n_live = total - degenerate

    g_q, init_q = initializers(INT8)
    node = next(n for n in g_q.node if n.op_type == "QuantizeLinear" and n.input[0] == "input")
    s_onnx, z_onnx = float(init_q[node.input[1]]), int(init_q[node.input[2]])
    s_mine, z_mine = F.activation_qparams(float(calib.min()), float(calib.max()))
    return {
        "weight_channels": total, "weight_scale_match": match, "weight_degenerate": degenerate,
        "weight_ok": match == n_live,
        "input_scale_onnx": s_onnx, "input_scale_formula": s_mine, "input_zero_point_onnx": z_onnx, "input_zero_point_formula": z_mine,
        "input_ok": abs(s_onnx / s_mine - 1) < 1e-4 and z_onnx == z_mine,
    }


def conv_ranges(path):
    g, init = initializers(path)
    rows = [{"node": n.name, "shape": list(init[n.input[1]].shape), "r": F.range_ratio(F.channel_ranges(init[n.input[1]]))} for n in g.node if n.op_type == "Conv"]
    median_r = float(np.median([r["r"] for r in rows]))
    return {"top3": sorted(rows, key=lambda r: -r["r"])[:3], "median_r": median_r, "median_bits": F.extra_bits(median_r), "n_conv": len(rows)}


# Якість

def quality(logits, y, ref_pred):
    pred = logits.argmax(1)
    b, c = F.paired_counts(y, ref_pred, pred)
    delta, se = F.paired_difference(b, c, len(y))
    return {
        "macro_f1": F.macro_f1(y, pred), "accuracy": F.accuracy(y, pred), "agreement": float((pred == ref_pred).mean()),
        "b": b, "c": c, "delta_acc": delta, "se": se, "differs_from_noise": bool(F.differs_from_noise(b, c)),
    }


# Затримка

def latency(sessions, x1):
    """Раунди: FP32 потім INT8; по 20 прогрівальних і 100 вимірів; у вимірі лише sess.run між двома perf_counter."""
    feed = {"input": x1}
    times = {name: [] for name in sessions}
    for _ in range(ROUNDS):
        for name, sess in sessions.items():
            for _ in range(WARMUP):
                sess.run(None, feed)
            t = []
            for _ in range(RUNS):
                t0 = time.perf_counter()
                sess.run(None, feed)
                t1 = time.perf_counter()
                t.append((t1 - t0) * 1000)
            times[name].append(t)
    out = {}
    for name, rounds in times.items():
        flat = [v for r in rounds for v in r]
        out[name] = {"p50_ms": F.percentile(flat, 50), "p95_ms": F.percentile(flat, 95), "p50_by_round_ms": [F.percentile(r, 50) for r in rounds], "times_ms": rounds}
    return out


# Середовище

def cpu_model():
    try:
        system = platform.system()
        if system == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if system == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except Exception:
        return platform.processor() or "невідомо"


def int8_features():
    """Ознаки цілочисельних інструкцій, якщо їх можна прочитати; інакше None."""
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                flags = next(line for line in f if line.startswith(("flags", "Features"))).split()
            return [x for x in flags if x in ("avx2", "avx512_vnni", "avx_vnni", "amx_int8", "asimddp")]
        if platform.system() == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.optional.arm.FEAT_DotProd"], text=True).strip()
            return ["FEAT_DotProd"] if out == "1" else []
    except Exception:
        pass
    return None


def environment():
    return {
        "cpu": cpu_model(), "logical_cores": os.cpu_count(), "int8_features": int8_features(),
        "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "numpy": np.__version__, "scikit_learn": sklearn.__version__, "pillow": PIL.__version__,
        "intra_op_threads": 1, "inter_op_threads": 1, "batch_size_latency": 1, "batch_size_quality": BATCH,
    }


# Звіт

def report(res):
    def table(header, rows):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])

    q, lat, ex, qt = res["quality"], res["latency"], res["export"], res["quantization"]
    env = res["environment"]
    lines = ["# Звіт ЛР4\n", "## Середовище\n", table(["Параметр", "Значення"], [[k, v] for k, v in env.items()]),
             "\n## 1. Експорт і відповідність\n",
             table(["Величина", "Значення"], [
                 ["max |z_ONNX − z_PyTorch|", f"{ex['max_abs_diff']:.3e}"], ["згода класів", f"{ex['class_agreement']:.4f}"],
                 ["macro-F1 PyTorch / ONNX FP32", f"{ex['macro_f1_torch']:.4f} / {ex['macro_f1_onnx']:.4f}"],
                 ["вузлів Conv / BatchNormalization", f"{ex['n_conv']} / {ex['n_batchnorm']}"],
                 ["час експорту, с", f"{ex['export_time_s']:.2f}"]]),
             "\n## 2. Калібрування й квантизація\n",
             table(["Величина", "Значення"], [
                 ["калібрувальна вибірка: n, сума імен", f"{res['calibration']['n']}, {res['calibration']['sum']}"],
                 ["за класами", ", ".join(f"{k} {v}" for k, v in res["calibration"]["classes"].items())],
                 ["час quant_pre_process, с", f"{qt['prep_time_s']:.2f}"], ["час quantize_static (per-channel), с", f"{qt['int8_time_s']:.2f}"],
                 ["s_c = α_c/127: збіглося каналів", f"{qt['scales']['weight_scale_match']} із {qt['scales']['weight_channels'] - qt['scales']['weight_degenerate']} (вироджених: {qt['scales']['weight_degenerate']})"],
                 ["вхід: s, z з формули / з графа", f"{qt['scales']['input_scale_formula']:.6g}, {qt['scales']['input_zero_point_formula']} / {qt['scales']['input_scale_onnx']:.6g}, {qt['scales']['input_zero_point_onnx']}"]]),
             "\n## 3. Якість\n",
             table(["Варіант", "macro-F1", "accuracy", "Згода з FP32", "b", "c", "Δacc ± SE", "Відрізняється від шуму"],
                   [[name, f"{v['macro_f1']:.4f}", f"{v['accuracy']:.4f}", f"{v['agreement']:.4f}", v["b"], v["c"], f"{v['delta_acc']:+.4f} ± {v['se']:.4f}", "так" if v["differs_from_noise"] else "ні"]
                    for name, v in (("FP32", q["fp32"]), ("INT8", q["int8"]), ("INT8, потензорні ваги", q["int8_per_tensor"]))]),
             f"\nСтандартна похибка частки правильних відповідей FP32 √(p(1−p)/n) = {q['accuracy_se_single']:.4f}; парна SE(INT8) = {q['int8']['se']:.4f}; відношення {q['accuracy_se_single'] / q['int8']['se']:.1f}.",
             "\n## 4. Діапазони каналів\n",
             table(["Згортка", "Форма ваги", "r"], [[r["node"], tuple(r["shape"]), f"{r['r']:.2f}"] for r in res["channel_ranges"]["top3"]]),
             f"\nМедіана r за {res['channel_ranges']['n_conv']} згортками: {res['channel_ranges']['median_r']:.2f}, log2 = {res['channel_ranges']['median_bits']:.2f} біта.",
             "\n## 5. Затримка\n",
             table(["Варіант", "Файл, МБ", "p50, мс", "p95, мс", "p50 за раундами, мс"],
                   [[n, f"{lat[k]['size_mb']:.2f}", f"{lat[k]['p50_ms']:.3f}", f"{lat[k]['p95_ms']:.3f}", ", ".join(f"{v:.3f}" for v in lat[k]["p50_by_round_ms"])] for n, k in (("FP32", "fp32"), ("INT8", "int8"))]),
             f"\nПрискорення p50_FP32 / p50_INT8 = {lat['speedup']:.2f}; відрізки p50 за раундами не перетинаються: {'так' if lat['intervals_disjoint'] else 'ні'}.",
             f"\nРозмір файлу FP32 / INT8 = {lat['fp32']['size_mb'] / lat['int8']['size_mb']:.2f}; p95_FP32 / p95_INT8 = {lat['fp32']['p95_ms'] / lat['int8']['p95_ms']:.2f}.",
             "\n## Звірка формул\n", table(["Формула", "Функція", "Еталон", "Відхилення або значення", "Збігається"], res["formulas"])]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="папка з seg_train і seg_test")
    parser.add_argument("--model", default=str(HERE.parent / "lab3" / "lab3_model.pt"))
    parser.add_argument("--split", default=str(HERE.parent / "lab3" / "split.csv"))
    parser.add_argument("--out", default=str(HERE / "lab4_results.json"))
    args = parser.parse_args()

    formula_rows, formulas_ok = F.verify()
    if not formulas_ok:
        fail("формули не збіглися з еталонами")
    print(f"формули: {len(formula_rows)} із {len(formula_rows)} збігаються")

    model, size, model_info = load_model(args.model)
    rows = read_rows(args.split)
    split = check_split(rows)
    calib_rows, calib_info = calibration_rows(rows)
    print(f"модель {model_info}, вхід {size}; поділ і калібрувальна вибірка збігаються з контролем")

    test_rows = [r for r in rows if r["part"] == "test"]  # порядок як у split.csv
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    x_test, x_calib = load_images(test_rows, args.data, size), load_images(calib_rows, args.data, size)
    print(f"зображень: test {len(x_test)}, калібрування {len(x_calib)}")

    # 1. Експорт і відповідність
    _, export_time = timed(export, model, size, FP32)
    sess_fp32 = session(FP32)
    z_torch, z_onnx = torch_logits(model, x_test), onnx_logits(sess_fp32, x_test)
    ops = Counter(n.op_type for n in onnx.load(str(FP32)).graph.node)
    exp = {
        "export_time_s": export_time, "max_abs_diff": float(np.abs(z_onnx - z_torch).max()),
        "class_agreement": float((z_onnx.argmax(1) == z_torch.argmax(1)).mean()),
        "macro_f1_torch": F.macro_f1(y, z_torch.argmax(1)), "macro_f1_onnx": F.macro_f1(y, z_onnx.argmax(1)),
        "n_conv": ops["Conv"], "n_batchnorm": ops["BatchNormalization"],
    }
    exp["matches_lab3_f1"] = round(exp["macro_f1_torch"], 4) == LAB3_TEST_F1
    if exp["max_abs_diff"] >= 1e-3:
        fail(f"різниця логітів {exp['max_abs_diff']:.2e} ≥ 1e-3: перевірте eval() і перетворення входу")
    print(f"експорт: max різниця логітів {exp['max_abs_diff']:.2e}, згода класів {exp['class_agreement']:.4f}, "
          f"macro-F1 {exp['macro_f1_torch']:.4f}, Conv {exp['n_conv']}, BatchNormalization {exp['n_batchnorm']}")
    if not exp["matches_lab3_f1"]:
        print(f"увага: macro-F1 PyTorch {exp['macro_f1_torch']:.4f} не дорівнює значенню ЛР3 {LAB3_TEST_F1}")

    # 2. Калібрування й квантизація
    _, prep_time = timed(quant_pre_process, str(FP32), str(PREP), skip_symbolic_shape=True)
    _, int8_time = timed(quantize, x_calib, True, INT8)
    _, pt_time = timed(quantize, x_calib, False, PTENSOR)
    scales = check_scales(x_calib)
    print(f"квантизація: підготовка {prep_time:.1f} с, INT8 {int8_time:.1f} с, потензорні ваги {pt_time:.1f} с; "
          f"масштаби ваг {'збігаються' if scales['weight_ok'] else 'НЕ збігаються'} з α/127, вхід {'збігається' if scales['input_ok'] else 'НЕ збігається'} з формулою")

    # 3. Якість
    sess_int8, sess_pt = session(INT8), session(PTENSOR)
    ref = z_onnx.argmax(1)
    q = {"fp32": quality(z_onnx, y, ref), "int8": quality(onnx_logits(sess_int8, x_test), y, ref), "int8_per_tensor": quality(onnx_logits(sess_pt, x_test), y, ref)}
    q["accuracy_se_single"] = F.accuracy_se(q["fp32"]["accuracy"], len(y))
    for name in ("int8", "int8_per_tensor"):
        v = q[name]
        print(f"{name}: macro-F1 {v['macro_f1']:.4f}, згода {v['agreement']:.4f}, b {v['b']}, c {v['c']}, "
              f"Δacc {v['delta_acc']:+.4f} ± {v['se']:.4f}, {'відрізняється від шуму' if v['differs_from_noise'] else 'не відрізняється від шуму'}")

    # 4. Діапазони каналів
    ranges = conv_ranges(FP32)
    print("діапазони: " + ", ".join(f"{r['node']} r = {r['r']:.2f}" for r in ranges["top3"]) + f"; медіана {ranges['median_r']:.2f} ({ranges['median_bits']:.2f} біта)")

    # 5. Затримка
    lat = latency({"fp32": sess_fp32, "int8": sess_int8}, np.ascontiguousarray(x_test[:1]))
    for name, path in (("fp32", FP32), ("int8", INT8)):
        lat[name]["size_mb"] = F.size_mb(os.path.getsize(path))
    lat["speedup"] = F.speedup(lat["fp32"]["p50_ms"], lat["int8"]["p50_ms"])
    lat["intervals_disjoint"] = F.intervals_disjoint(lat["fp32"]["p50_by_round_ms"], lat["int8"]["p50_by_round_ms"])
    print(f"затримка: FP32 p50 {lat['fp32']['p50_ms']:.3f} мс, p95 {lat['fp32']['p95_ms']:.3f}; INT8 p50 {lat['int8']['p50_ms']:.3f} мс, p95 {lat['int8']['p95_ms']:.3f}; "
          f"прискорення {lat['speedup']:.2f}, зміна {'виміряна' if lat['intervals_disjoint'] else 'не виміряна'}")

    res = {
        "environment": environment(), "split_control": split, "calibration": calib_info, "export": exp,
        "quantization": {"prep_time_s": prep_time, "int8_time_s": int8_time, "per_tensor_time_s": pt_time, "scales": scales},
        "quality": q, "channel_ranges": ranges, "latency": lat, "formulas": formula_rows,
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.out).with_name("lab4_report.md").write_text(report(res), encoding="utf-8")
    print(f"збережено {Path(args.out).name} і lab4_report.md")


if __name__ == "__main__":
    main()