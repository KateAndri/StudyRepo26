# rppg_hrv_prototype.py
# Прототип расчетной модели проверки гипотезы:
# Бесконтактная ФПГ (rPPG) по видео с камеры для оценки метрик ВСР.
# Запуск: python rppg_hrv_prototype.py

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch

FS_CAM = 30
FS_REF = 250
DURATION = 60
SEED = 42


class RPPGExtractor:
    """Модуль извлечения rPPG из RGB-потока (Green / CHROM / POS)."""

    def __init__(self, fs=FS_CAM):
        self.fs = fs

    @staticmethod
    def _bandpass(sig, fs, low=0.7, high=3.5, order=3):
        b, a = butter(order, [low / (fs / 2), high / (fs / 2)], btype="band")
        return filtfilt(b, a, sig)

    def green(self, rgb):
        g = rgb[:, 1] / (rgb[:, 1].mean() + 1e-9)
        return self._bandpass(g - g.mean(), self.fs)

    def chrom(self, rgb):
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        x = 3 * r - 2 * g
        y = 1.5 * r + g - 1.5 * b
        xn = x / (x.mean() + 1e-9)
        yn = y / (y.mean() + 1e-9)
        alpha = np.std(xn) / (np.std(yn) + 1e-9)
        pulse = xn - alpha * yn
        return self._bandpass(pulse - pulse.mean(), self.fs)

    def pos(self, rgb):
        cn = rgb / (rgb.mean(axis=0, keepdims=True) + 1e-9)
        s1 = cn[:, 1] - cn[:, 2]
        s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
        alpha = np.std(s1) / (np.std(s2) + 1e-9)
        h = s1 + alpha * s2
        return self._bandpass(h - h.mean(), self.fs)


class HRVAnalyzer:
    """Детекция пиков с субкадровой интерполяцией и расчёт метрик ВСР."""

    @staticmethod
    def detect_peaks(sig, fs):
        sig = sig - sig.mean()
        prom = max(np.percentile(sig, 60) - np.percentile(sig, 10),
                   0.2 * np.std(sig))
        peaks, _ = find_peaks(sig, distance=int(0.4 * fs), prominence=prom)
        t = []
        for k in peaks:
            if 0 < k < len(sig) - 1:
                y0, y1, y2 = sig[k - 1], sig[k], sig[k + 1]
                denom = y0 - 2 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                delta = np.clip(delta, -0.5, 0.5)
                t.append((k + delta) / fs)
            else:
                t.append(k / fs)
        return np.array(t)

    @staticmethod
    def rr_intervals(t_peaks):
        rr = np.diff(t_peaks) * 1000.0
        rr = rr[(rr >= 300) & (rr <= 2000)]
        if len(rr) < 5:
            return rr
        med = np.median(rr)
        return rr[np.abs(rr - med) < 0.25 * med]

    @staticmethod
    def metrics(rr_ms):
        if len(rr_ms) < 10:
            return {}
        rr = rr_ms / 1000.0
        mean_rr = rr.mean()
        sdnn = rr.std(ddof=1) * 1000.0
        rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0
        pnn50 = np.mean(np.abs(np.diff(rr_ms)) > 50) * 100.0
        hr = 60.0 / mean_rr

        t_rr = np.cumsum(rr)
        t_rr -= t_rr[0]
        t_uni = np.arange(0, t_rr[-1], 1 / 4.0)
        if len(t_uni) > 8:
            rr_i = np.interp(t_uni, t_rr, rr)
            rr_i -= rr_i.mean()
            f, pxx = welch(rr_i, fs=4.0, nperseg=min(256, len(rr_i)))
            lf = np.trapz(pxx[(f >= 0.04) & (f < 0.15)],
                          f[(f >= 0.04) & (f < 0.15)])
            hf = np.trapz(pxx[(f >= 0.15) & (f < 0.4)],
                          f[(f >= 0.15) & (f < 0.4)])
            lf_hf = lf / (hf + 1e-9)
        else:
            lf = hf = lf_hf = np.nan

        d_rr = np.diff(rr_ms)
        sd1 = np.std(d_rr, ddof=1) / np.sqrt(2)
        sd2 = np.sqrt(max(2 * np.std(rr_ms, ddof=1) ** 2
                          - 0.5 * np.std(d_rr, ddof=1) ** 2, 0))

        bins = np.arange(300, 2001, 50)
        hist, edges = np.histogram(rr_ms, bins=bins)
        if hist.sum() > 0:
            idx_max = np.argmax(hist)
            amo = hist[idx_max] / hist.sum() * 100.0
            mo = np.mean(edges[idx_max:idx_max + 2]) / 1000.0
            mx_dmn = (rr_ms.max() - rr_ms.min()) / 1000.0
            si = amo / (2 * mo * mx_dmn + 1e-9)
        else:
            si = np.nan

        return {
            "HR": hr, "SDNN": sdnn, "RMSSD": rmssd, "pNN50": pnn50,
            "LF": lf, "HF": hf, "LF_HF": lf_hf,
            "SD1": sd1, "SD2": sd2, "SI": si,
        }


def generate_ppg_with_hrv(mean_hr=72, lf_pow=0.6, hf_pow=0.4,
                          seed=0, duration=DURATION):
    rng = np.random.default_rng(seed)
    t_beats = [0.0]
    rr_base = 60.0 / mean_hr
    while t_beats[-1] < duration:
        t = t_beats[-1]
        rr = (rr_base
              + lf_pow * 0.06 * np.sin(2 * np.pi * 0.10 * t + rng.uniform(0, 2 * np.pi))
              + hf_pow * 0.05 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
              + rng.normal(0, 0.015))
        rr = np.clip(rr, 0.45, 1.6)
        t_beats.append(t + rr)
    t_beats = np.array([t for t in t_beats if t <= duration])

    fs_hi = 1000
    n_hi = int(duration * fs_hi)
    impulses = np.zeros(n_hi)
    idx = np.clip((t_beats * fs_hi).astype(int), 0, n_hi - 1)
    impulses[idx] = 1.0

    tt = np.arange(0, 0.8, 1 / fs_hi)
    template = (np.exp(-((tt - 0.12) / 0.045) ** 2)
                + 0.35 * np.exp(-((tt - 0.32) / 0.07) ** 2))
    ppg_hi = np.convolve(impulses, template)[:n_hi]
    ppg_hi = (ppg_hi - ppg_hi.mean()) / (ppg_hi.std() + 1e-9)

    t_cam = np.arange(0, duration, 1 / FS_CAM)
    t_ref = np.arange(0, duration, 1 / FS_REF)
    return (t_cam, np.interp(t_cam, np.arange(n_hi) / fs_hi, ppg_hi),
            t_ref, np.interp(t_ref, np.arange(n_hi) / fs_hi, ppg_hi))


def simulate_rgb_skin(ppg_cam, phototype="III", lighting=True,
                      motion=True, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ppg_cam)
    t = np.arange(n) / FS_CAM
    bases = {
        "I": np.array([0.88, 0.72, 0.65]),
        "II": np.array([0.84, 0.66, 0.58]),
        "III": np.array([0.76, 0.56, 0.46]),
        "IV": np.array([0.65, 0.45, 0.35]),
        "V": np.array([0.48, 0.32, 0.24]),
        "VI": np.array([0.32, 0.21, 0.16]),
    }
    base = bases[phototype]
    pulse_vec = np.array([0.25, 1.00, 0.15]) * 0.035

    ilum = np.ones(n)
    if lighting:
        ilum += 0.08 * np.sin(2 * np.pi * 0.03 * t) \
              + 0.04 * np.sin(2 * np.pi * 0.07 * t + 1.1) \
              + rng.normal(0, 0.01, n)
    if motion:
        m = np.cumsum(rng.normal(0, 0.002, n))
        m = m - np.linspace(m[0], m[-1], n)
        ilum += 0.15 * m + (rng.random(n) < 0.01) * rng.normal(0, 0.15, n)

    rgb = np.zeros((n, 3))
    for c in range(3):
        rgb[:, c] = base[c] * ilum * (1 + pulse_vec[c] * ppg_cam)
        rgb[:, c] += rng.normal(0, 0.004, n) * base[c]
    return rgb


def run_validation(n_records=30):
    ext = RPPGExtractor(FS_CAM)
    rng = np.random.default_rng(SEED)
    rows = []

    for i in range(n_records):
        mean_hr = rng.uniform(58, 88)
        t_cam, ppg_cam, t_ref, ppg_ref = generate_ppg_with_hrv(
            mean_hr=mean_hr, lf_pow=rng.uniform(0.4, 0.9),
            hf_pow=rng.uniform(0.3, 0.8), seed=SEED + i
        )
        peaks_ref = HRVAnalyzer.detect_peaks(ppg_ref, FS_REF)
        met_ref = HRVAnalyzer.metrics(HRVAnalyzer.rr_intervals(peaks_ref))

        rgb = simulate_rgb_skin(ppg_cam, "III", True, True, seed=SEED + 100 + i)
        rppg = ext.pos(rgb)
        peaks_pos = HRVAnalyzer.detect_peaks(rppg, FS_CAM)
        met_pos = HRVAnalyzer.metrics(HRVAnalyzer.rr_intervals(peaks_pos))

        if met_ref and met_pos:
            row = {"id": i}
            for k in ["HR", "SDNN", "RMSSD", "pNN50", "LF_HF", "SI"]:
                row[f"{k}_ref"] = met_ref[k]
                row[f"{k}_pos"] = met_pos[k]
            rows.append(row)

    df = pd.DataFrame(rows)
    print(f"Валидация POS vs reference (N={len(df)}):")
    for k in ["HR", "SDNN", "RMSSD", "pNN50", "LF_HF", "SI"]:
        ref = df[f"{k}_ref"].values
        est = df[f"{k}_pos"].values
        mask = np.isfinite(ref) & np.isfinite(est)
        ref, est = ref[mask], est[mask]
        r = np.corrcoef(ref, est)[0, 1]
        mae = np.mean(np.abs(ref - est))
        print(f"{k:6s} | ref={ref.mean():7.2f}±{ref.std():6.2f} | "
              f"pos={est.mean():7.2f}±{est.std():6.2f} | r={r:.3f} | MAE={mae:.2f}")
    return df


if __name__ == "__main__":
    run_validation()