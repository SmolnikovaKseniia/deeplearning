"""Формули ЛР4 у явному вигляді. verify() звіряє їх із бібліотеками та симуляціями."""
import numpy as np
from sklearn.metrics import f1_score


# Метрики якості

def macro_f1(y, pred, k=6):
    """F1_k = 2 TP_k / (2 TP_k + FP_k + FN_k); macro-F1 = (1 / K) sum_k F1_k. Нульовий знаменник дає 0."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)  # рядки — справжній клас
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    return float(np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean())


def accuracy(y, pred):
    """acc = (кількість збігів) / n."""
    return float((y == pred).mean())


def accuracy_se(p, n):
    """Стандартна похибка частки правильних відповідей однієї моделі: sqrt(p (1 - p) / n)."""
    return float(np.sqrt(p * (1 - p) / n))


# Парне порівняння двох варіантів на одних і тих самих зображеннях

def paired_counts(y, pred_ref, pred_new):
    """b: новий варіант правильний, еталонний помиляється; c: навпаки."""
    return int(((pred_new == y) & (pred_ref != y)).sum()), int(((pred_ref == y) & (pred_new != y)).sum())


def paired_difference(b, c, n):
    """Delta_acc = (b - c) / n;  SE(Delta_acc) ≈ sqrt(b + c) / n  (за рівної точності b ~ Bin(b + c, 1/2))."""
    return (b - c) / n, float(np.sqrt(b + c) / n)


def differs_from_noise(b, c):
    """Різниця якості відрізняється від шуму, якщо |b - c| > 2 sqrt(b + c)."""
    return abs(b - c) > 2 * np.sqrt(b + c)


# Діапазони ваг і квантування

def channel_ranges(w):
    """alpha_c = max |w| за всіма елементами вихідного каналу c; w: (C_out, C_in, kH, kW)."""
    return np.abs(w).reshape(w.shape[0], -1).max(axis=1)


def range_ratio(alpha):
    """r = max_c alpha_c / median_c alpha_c."""
    return float(alpha.max() / np.median(alpha))


def extra_bits(r):
    """Перехід до потензорних ваг коштує каналу з діапазоном alpha_c приблизно log2(max alpha / alpha_c) біта."""
    return float(np.log2(r))


def weight_scale(alpha):
    """Симетричне int8 для ваг: s_c = alpha_c / 127, q = clip(round(w / s_c), -127, 127), w^ = s_c q."""
    return alpha / 127


def activation_qparams(lo, hi):
    """uint8 для активацій (MinMax): діапазон розширюється до нуля; s = (hi - lo) / 255, z = round(-lo / s)."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255
    return scale, int(np.clip(np.round(-lo / scale), 0, 255))


def quantize(x, scale, zero_point, qmin, qmax):
    """q = clip(round(x / s) + z, qmin, qmax); округлення до найближчого парного."""
    return np.clip(np.round(x / scale) + zero_point, qmin, qmax)


def dequantize(q, scale, zero_point):
    """x^ = s (q - z)."""
    return scale * (q - zero_point)


# Затримка

def percentile(values, p):
    """p-й процентиль із лінійною інтерполяцією: позиція (n - 1) p / 100 у відсортованому ряді."""
    v = np.sort(np.asarray(values, dtype=float))
    pos = (len(v) - 1) * p / 100
    lo = int(np.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return float(v[lo] + (v[hi] - v[lo]) * (pos - lo))


def speedup(p50_fp32, p50_int8):
    """Прискорення = p50_FP32 / p50_INT8."""
    return p50_fp32 / p50_int8


def intervals_disjoint(a, b):
    """Зміна затримки виміряна, якщо відрізки [min, max] значень p50 за раундами не перетинаються."""
    return max(a) < min(b) or max(b) < min(a)


def size_mb(n_bytes):
    """Розмір файлу = кількість байтів / 10^6."""
    return n_bytes / 1e6


# Звірка

def verify():
    """Повертає (рядки таблиці, чи все збіглося)."""
    rng = np.random.default_rng(0)
    rows = []

    def add(formula, func, ref, value, ok):
        rows.append([formula, func, ref, value, "так" if ok else "ні"])

    y, p = rng.integers(0, 6, 500), rng.integers(0, 6, 500)
    d = abs(macro_f1(y, p) - f1_score(y, p, average="macro", labels=list(range(6))))
    add("F1_k, macro-F1", "macro_f1", "sklearn f1_score", f"{d:.1e}", d < 1e-12)

    m, n = 11, 1502
    sim = ((2 * rng.binomial(m, 0.5, 200_000) - m) / n).std()
    se = paired_difference(6, 5, n)[1]
    add("SE(Δacc) = √(b+c)/n", "paired_difference", "симуляція b ~ Bin(b+c, 1/2)", f"{se:.5f} проти {sim:.5f}", abs(se - sim) < 1e-4)

    w = np.stack([np.full((3, 3, 3), a) for a in (1.0, 2.0, 4.0)])
    r = range_ratio(channel_ranges(w))
    add("r = max α / median α; log2 r", "range_ratio, extra_bits", "ручний приклад α = 1, 2, 4", f"r = {r:.1f}, {extra_bits(r):.1f} біта", r == 2 and extra_bits(r) == 1)

    # Помилка квантування: крок потензорних ваг більший у r разів, тож MSE більша приблизно в r^2 разів
    ch = np.stack([rng.normal(0, 1, 20_000), rng.normal(0, 3.44, 20_000)])
    alpha = np.abs(ch).max(axis=1)
    step_c, step_t = weight_scale(alpha), weight_scale(alpha.max())
    err = lambda s: ((ch[0] - dequantize(quantize(ch[0], s, 0, -127, 127), s, 0)) ** 2).mean()
    ratio, r0 = err(step_t) / err(step_c[0]), (alpha.max() / alpha[0]) ** 2
    add("крок ×r, MSE ×r²", "weight_scale, quantize", "MSE каналу з меншим діапазоном", f"{ratio:.1f} проти r² = {r0:.1f}", abs(ratio / r0 - 1) < 0.1)

    s, z = activation_qparams(-1.5, 2.5)
    xs = np.linspace(-1.5, 2.5, 10_001)
    err_max = np.abs(xs - dequantize(quantize(xs, s, z, 0, 255), s, z)).max()
    exact_zero = dequantize(quantize(0.0, s, z, 0, 255), s, z) == 0
    add("s = (hi − lo)/255, z = round(−lo/s)", "activation_qparams", "похибка ≤ s/2, нуль точно", f"{err_max:.1e} ≤ {s / 2:.1e}", bool(exact_zero) and err_max <= s / 2 + 1e-12)

    t = rng.normal(size=300)
    d = max(abs(percentile(t, q) - np.percentile(t, q)) for q in (50, 95))
    add("p50, p95", "percentile", "np.percentile", f"{d:.1e}", d < 1e-12)

    return rows, all(r[-1] == "так" for r in rows)
