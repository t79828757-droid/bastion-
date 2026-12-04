import os
import subprocess
import numpy as np
from scipy import signal
from pedalboard import (
    Pedalboard, Reverb, Delay, HighpassFilter, LowShelfFilter,
    PeakFilter, LowpassFilter, Distortion, Compressor, Limiter, Gain
)
from pedalboard.io import AudioFile

BASE_DIR = r"E:\Bastion sounds"
SR = 44100


# ==============================================================================
# БАЗОВЫЕ ФИЗИЧЕСКИЕ ПРИМИТИВЫ (шум, удары, металл, дуги, свист)
# ==============================================================================

def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    out = np.fft.irfft(spec * scale, n=n)
    return (out / (np.max(np.abs(out)) + 1e-12)).astype(np.float64)


def bp_filter(x: np.ndarray, lo: float, hi: float, order: int = 3) -> np.ndarray:
    nyq = SR * 0.5
    lo_c = np.clip(lo / nyq, 0.0005, 0.95)
    hi_c = np.clip(hi / nyq, lo_c + 0.001, 0.98)
    sos = signal.butter(order, [lo_c, hi_c], btype="band", output="sos")
    return signal.sosfilt(sos, x)


def lp_filter(x: np.ndarray, hi: float, order: int = 3) -> np.ndarray:
    sos = signal.butter(order, np.clip(hi / (SR * 0.5), 0.001, 0.98), btype="low", output="sos")
    return signal.sosfilt(sos, x)


def hp_filter(x: np.ndarray, lo: float, order: int = 3) -> np.ndarray:
    sos = signal.butter(order, np.clip(lo / (SR * 0.5), 0.0005, 0.95), btype="high", output="sos")
    return signal.sosfilt(sos, x)


def sweep_bp(x: np.ndarray, f_curve: np.ndarray, q_curve: np.ndarray, block: int = 64) -> np.ndarray:
    """Плавающий резонансный полосовой фильтр — основа живого ветра, свиста и щитов."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    zi = np.zeros(2, dtype=np.float64)
    for i in range(0, n, block):
        end = min(i + block, n)
        mid = min(i + block // 2, n - 1)
        fc = float(np.clip(f_curve[mid], 45.0, SR * 0.42))
        q = float(np.clip(q_curve[mid], 0.7, 55.0))
        w0 = 2.0 * np.pi * fc / SR
        alpha = np.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
        a = np.array([1.0, -2.0 * np.cos(w0) / a0, (1.0 - alpha) / a0], dtype=np.float64)
        out[i:end], zi = signal.lfilter(b, a, x[i:end], zi=zi)
    return out


def sub_drop(n: int, f_start: float, f_end: float, drop_rate: float, decay_rate: float) -> np.ndarray:
    """Тяжёлый кинематографический провал саб-баса."""
    t = np.arange(n, dtype=np.float64) / SR
    freqs = f_end + (f_start - f_end) * np.exp(-t * drop_rate)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SR
    env = np.exp(-t * decay_rate)
    atk = min(int(SR * 0.004), n)
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    return np.sin(phase) * env


def metal_clang(n: int, base_hz: float, decay: float, rng: np.random.Generator,
                ratios=(1.0, 1.47, 2.09, 2.86, 3.74, 4.91)) -> np.ndarray:
    """Многотонный металлический звон — негармонические моды стали."""
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for idx, r in enumerate(ratios):
        jitter = rng.uniform(0.985, 1.015)
        amp = 1.0 / (idx + 1.0) ** 0.75
        d = decay * (1.0 + idx * 0.35)
        sig += amp * np.sin(2.0 * np.pi * base_hz * r * jitter * t) * np.exp(-t * d)
    # Резкий стальной щелчок в момент контакта
    burst = bp_filter(rng.standard_normal(n), base_hz * 1.5, min(9000.0, base_hz * 12.0))
    sig += burst * np.exp(-t * (decay * 4.5)) * 0.65
    return sig / (np.max(np.abs(sig)) + 1e-12)


def electric_crackle(n: int, density: float, rng: np.random.Generator) -> np.ndarray:
    """Треск и искры электрической дуги."""
    out = np.zeros(n, dtype=np.float64)
    n_sparks = max(8, int((n / SR) * density))
    for _ in range(n_sparks):
        pos = int(rng.integers(0, max(1, n - 400)))
        dur = int(rng.integers(int(SR * 0.003), int(SR * 0.022)))
        end = min(n, pos + dur)
        seg_n = end - pos
        t = np.arange(seg_n, dtype=np.float64) / SR
        f = rng.uniform(1400.0, 6500.0)
        spark = (rng.standard_normal(seg_n) * 0.7 + np.sin(2.0 * np.pi * f * t) * 0.3)
        spark *= np.exp(-t * rng.uniform(120.0, 420.0))
        out[pos:end] += spark * rng.uniform(0.3, 1.0)
    out = hp_filter(out, 900.0)
    return out / (np.max(np.abs(out)) + 1e-12)


def save_mono_mp3(sig: np.ndarray, out_mp3: str,
                  room_size: float = 0.72, reverb_mix: float = 0.45,
                  reverb_lpf: float = 2800.0, bass_db: float = 6.0,
                  drive_db: float = 5.0, tail_sec: float = 1.2,
                  out_gain_db: float = -0.5, mid_boost: tuple | None = None):
    os.makedirs(os.path.dirname(out_mp3), exist_ok=True)
    sig = sig.astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig / peak * 0.90

    pad = int(SR * tail_sec)
    padded = np.pad(sig, (0, pad), mode="constant")

    if reverb_mix > 0.01 and tail_sec > 0.05:
        wet = Pedalboard([
            Reverb(room_size=room_size, damping=0.58, wet_level=1.0, dry_level=0.0, width=0.0),
            LowpassFilter(cutoff_frequency_hz=reverb_lpf),
        ])(padded[np.newaxis, :], SR)[0]
        mixed = padded + wet * reverb_mix
    else:
        mixed = padded

    fx = [
        HighpassFilter(cutoff_frequency_hz=26.0),
        LowShelfFilter(cutoff_frequency_hz=115.0, gain_db=bass_db),
    ]
    if mid_boost is not None:
        fx.append(PeakFilter(cutoff_frequency_hz=mid_boost[0], gain_db=mid_boost[1], q=1.1))
    fx.extend([
        Distortion(drive_db=drive_db),
        Compressor(threshold_db=-14.0, ratio=3.5, attack_ms=5.0, release_ms=95.0),
        Limiter(threshold_db=-0.8, release_ms=75.0),
        Gain(gain_db=out_gain_db),
    ])

    out = Pedalboard(fx)(mixed[np.newaxis, :], SR)[0]
    fade = min(int(SR * 0.25), len(out) // 3)
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    out = np.clip(out, -1.0, 1.0)[np.newaxis, :]

    tmp_wav = out_mp3 + ".tmp.wav"
    with AudioFile(tmp_wav, "w", SR, 1) as f:
        f.write(out)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", tmp_wav,
            "-ac", "1", "-ar", str(SR),
            "-c:a", "libmp3lame", "-b:a", "192k",
            out_mp3,
        ],
        check=True,
    )
    os.remove(tmp_wav)
    rel = os.path.relpath(out_mp3, BASE_DIR)
    print(f"  OK -> {rel}")


# ==============================================================================
# 06_emp_blast — ВЫСТРЕЛ ПУШКИ / ЭМИ-РАЗРЯДКА
# ==============================================================================

def build_06_emp_blast(rng: np.random.Generator):
    d = os.path.join(BASE_DIR, "06_emp_blast")
    print("\n[06_emp_blast]")

    # 1. Главный ЭМИ-выстрел (вакуумный всос -> взрыв -> треск электроники)
    pre_n = int(SR * 0.16)
    blast_n = int(SR * 2.1)
    n = pre_n + blast_n
    sig = np.zeros(n, dtype=np.float64)

    # Вакуумный "всос" воздуха за 160 мс до выстрела
    pt = np.linspace(0.0, 1.0, pre_n)
    suck = sweep_bp(pink_noise(pre_n, rng), 320.0 + 2100.0 * (pt ** 2.2), np.full(pre_n, 8.0))
    suck *= (pt ** 2.5) * 0.55
    sig[:pre_n] += suck

    # Тело выстрела
    bt = np.arange(blast_n, dtype=np.float64) / SR
    sub = sub_drop(blast_n, 165.0, 31.0, drop_rate=11.0, decay_rate=1.8)
    punch = lp_filter(pink_noise(blast_n, rng), 1800.0) * np.exp(-bt * 6.0)
    arc = electric_crackle(blast_n, density=55.0, rng=rng) * np.exp(-bt * 1.45)
    ring = sweep_bp(pink_noise(blast_n, rng), 1900.0 * np.exp(-bt * 2.6) + 180.0, np.full(blast_n, 14.0))
    ring *= np.exp(-bt * 1.8)

    sig[pre_n:] += sub * 0.95 + punch * 0.85 + arc * 0.42 + ring * 0.55
    save_mono_mp3(
        sig, os.path.join(d, "emp_01_cannon_fire.mp3"),
        room_size=0.88, reverb_mix=0.68, bass_db=9.5, drive_db=9.5,
        tail_sec=2.0, out_gain_db=0.0, mid_boost=(1100.0, 3.5),
    )

    # 2. Массовая ЭМИ-нова / перегрузка (глубже, шире, злее)
    pre_n = int(SR * 0.24)
    blast_n = int(SR * 2.8)
    n = pre_n + blast_n
    sig = np.zeros(n, dtype=np.float64)

    pt = np.linspace(0.0, 1.0, pre_n)
    suck = sweep_bp(pink_noise(pre_n, rng), 200.0 + 1800.0 * (pt ** 2.0), np.full(pre_n, 10.0))
    sig[:pre_n] += suck * (pt ** 2.4) * 0.65

    bt = np.arange(blast_n, dtype=np.float64) / SR
    sub = sub_drop(blast_n, 130.0, 27.0, drop_rate=7.5, decay_rate=1.15)
    shock = lp_filter(pink_noise(blast_n, rng), 1400.0) * np.exp(-bt * 3.8)
    arc = electric_crackle(blast_n, density=75.0, rng=rng) * np.exp(-bt * 0.95)
    metal = metal_clang(blast_n, 155.0, 2.2, rng) * 0.40

    sig[pre_n:] += sub * 1.05 + shock * 0.80 + arc * 0.50 + metal
    save_mono_mp3(
        sig, os.path.join(d, "emp_02_overload_nova.mp3"),
        room_size=0.93, reverb_mix=0.82, bass_db=11.0, drive_db=11.0,
        tail_sec=2.6, out_gain_db=0.0, mid_boost=(850.0, 3.0),
    )

    # 3. Короткий энергетический разряд / выстрел (под серию)
    blast_n = int(SR * 1.1)
    bt = np.arange(blast_n, dtype=np.float64) / SR
    sub = sub_drop(blast_n, 210.0, 44.0, drop_rate=18.0, decay_rate=4.2)
    snap = bp_filter(pink_noise(blast_n, rng), 350.0, 5200.0) * np.exp(-bt * 16.0)
    arc = electric_crackle(blast_n, density=45.0, rng=rng) * np.exp(-bt * 3.5)
    sig = sub * 0.85 + snap * 0.80 + arc * 0.45
    save_mono_mp3(
        sig, os.path.join(d, "emp_03_emp_short_pop.mp3"),
        room_size=0.68, reverb_mix=0.45, bass_db=7.5, drive_db=8.5,
        tail_sec=1.1, out_gain_db=-1.5, mid_boost=(1600.0, 3.5),
    )


# ==============================================================================
# 07_shield — ГОЛОГРАФИЧЕСКИЙ ЩИТ (разворот, 3 попадания, пробитие)
# ==============================================================================

def build_07_shield(rng: np.random.Generator):
    d = os.path.join(BASE_DIR, "07_shield")
    print("\n[07_shield]")

    # 1. Разворот щита (резкий энерго-щелчок + раскрытие силового поля)
    n = int(SR * 1.25)
    t = np.linspace(0.0, 1.0, n)
    ts = np.arange(n, dtype=np.float64) / SR
    f_rise = 260.0 + 1750.0 * (1.0 - np.exp(-ts * 5.2))
    field = sweep_bp(pink_noise(n, rng), f_rise, np.full(n, 22.0))
    field2 = sweep_bp(pink_noise(n, rng), f_rise * 1.5, np.full(n, 18.0))
    env = (1.0 - np.exp(-ts * 30.0)) * np.exp(-ts * 2.2)
    lock_click = metal_clang(n, 640.0, 14.0, rng) * 0.45
    sub = sub_drop(n, 120.0, 52.0, drop_rate=9.0, decay_rate=3.0) * 0.60
    sig = (field * 0.75 + field2 * 0.35) * env + lock_click + sub
    save_mono_mp3(
        sig, os.path.join(d, "shield_01_deploy.mp3"),
        room_size=0.72, reverb_mix=0.52, reverb_lpf=4500.0,
        bass_db=6.5, drive_db=5.5, tail_sec=1.2, out_gain_db=-1.0,
    )

    # 2-4. Три "подходящих" попадания по щиту (от звонкого до тяжёлого перегруженного)
    hits = [
        ("shield_02_hit_light.mp3", 0.70, 920.0, 145.0, 52.0, 7.5, 5.5, -2.5),
        ("shield_03_hit_mid.mp3",   0.95, 680.0, 130.0, 42.0, 9.0, 7.5, -1.0),
        ("shield_04_hit_heavy.mp3", 1.25, 480.0, 115.0, 34.0, 10.5, 9.5, 0.0),
    ]
    for name, dur, ring_hz, sub_hi, sub_lo, bass_db, drv, gain in hits:
        n = int(SR * dur)
        ts = np.arange(n, dtype=np.float64) / SR
        bell = metal_clang(n, ring_hz, 7.5, rng, ratios=(1.0, 1.5, 2.02, 2.98, 4.1))
        # Энергетическое "приседание" поля от удара
        f_dip = ring_hz * (0.78 + 0.45 * np.exp(-ts * 12.0))
        buzz = sweep_bp(pink_noise(n, rng), f_dip, np.full(n, 16.0)) * np.exp(-ts * 4.5)
        sub = sub_drop(n, sub_hi, sub_lo, drop_rate=16.0, decay_rate=5.0)
        sparks = electric_crackle(n, density=40.0, rng=rng) * np.exp(-ts * 6.5)
        sig = bell * 0.55 + buzz * 0.65 + sub * 0.90 + sparks * 0.35
        save_mono_mp3(
            sig, os.path.join(d, name),
            room_size=0.76, reverb_mix=0.55, reverb_lpf=4200.0,
            bass_db=bass_db, drive_db=drv, tail_sec=1.3, out_gain_db=gain,
        )

    # 5. Пробитие / разрушение щита (срыв питания вниз + звон осколков + искры)
    n = int(SR * 1.9)
    ts = np.arange(n, dtype=np.float64) / SR
    collapse = sweep_bp(pink_noise(n, rng), 1850.0 * np.exp(-ts * 2.4) + 85.0, np.full(n, 18.0))
    collapse *= np.exp(-ts * 1.35)
    shatter = metal_clang(n, 1380.0, 5.5, rng, ratios=(1.0, 1.29, 1.73, 2.41, 3.17, 4.53))
    shatter2 = metal_clang(n, 2150.0, 7.0, rng, ratios=(1.0, 1.37, 1.91, 2.66))
    sparks = electric_crackle(n, density=95.0, rng=rng) * np.exp(-ts * 1.2)
    sub = sub_drop(n, 150.0, 30.0, drop_rate=9.0, decay_rate=2.0)
    sig = collapse * 0.75 + shatter * 0.45 + shatter2 * 0.30 + sparks * 0.60 + sub * 0.95
    save_mono_mp3(
        sig, os.path.join(d, "shield_05_break.mp3"),
        room_size=0.86, reverb_mix=0.70, reverb_lpf=5200.0,
        bass_db=9.5, drive_db=9.5, tail_sec=1.8, out_gain_db=0.0,
    )


# ==============================================================================
# 08_combat_dash — КОРОТКИЙ БОЕВОЙ РЫВОК / ТАРАН
# ==============================================================================

def build_08_combat_dash(rng: np.random.Generator):
    d = os.path.join(BASE_DIR, "08_combat_dash")
    print("\n[08_combat_dash]")

    dashes = [
        # (имя, длина_сек, f_пик, f_хвост, q, бас, драйв, гейн)
        ("dash_01_short_burst.mp3", 0.58, 1650.0, 320.0, 16.0, 8.5, 7.5, -0.5),
        ("dash_02_heavy_ram.mp3",   0.82, 1280.0, 210.0, 14.0, 11.0, 9.5, 0.0),
        ("dash_03_micro_hop.mp3",   0.42, 1950.0, 480.0, 18.0, 6.5, 6.0, -2.5),
    ]
    for name, dur, f_hi, f_lo, q_val, bass_db, drv, gain in dashes:
        n = int(SR * dur)
        t = np.linspace(0.0, 1.0, n)
        ts = np.arange(n, dtype=np.float64) / SR

        # Резкий срыв с места (доплеровский провал прямо на рывке)
        f_curve = f_lo + (f_hi - f_lo) * np.exp(-t * 3.8) + 180.0 * np.sin(np.pi * t)
        env = np.sin(np.pi * (t ** 0.55)) ** 1.15

        whistle = sweep_bp(pink_noise(n, rng), f_curve, np.full(n, q_val))
        air = sweep_bp(pink_noise(n, rng), f_curve * 0.55, np.full(n, 2.0))
        pop = sub_drop(n, 160.0, 38.0, drop_rate=22.0, decay_rate=8.5)
        jet = bp_filter(pink_noise(n, rng), 180.0, 2600.0) * np.exp(-ts * 7.0)

        sig = (whistle * 0.72 + air * 0.65) * env + pop * 0.90 + jet * 0.50
        save_mono_mp3(
            sig, os.path.join(d, name),
            room_size=0.68, reverb_mix=0.45, reverb_lpf=3200.0,
            bass_db=bass_db, drive_db=drv, tail_sec=0.85, out_gain_db=gain,
        )


# ==============================================================================
# 09_heavy_impact — КОНТАКТНЫЕ УДАРЫ КУЛАКОМ И СЛЭМ В ЗЕМЛЮ
# ==============================================================================

def build_09_heavy_impact(rng: np.random.Generator):
    d = os.path.join(BASE_DIR, "09_heavy_impact")
    print("\n[09_heavy_impact]")

    impacts = [
        # (имя, длина, металл_Гц, sub_hi, sub_lo, sub_dec, room, rev_mix, бас, драйв, гейн, tail)
        ("impact_01_steel_punch.mp3", 1.05, 310.0, 145.0, 34.0, 3.6, 0.76, 0.55, 9.5,  9.0, -0.5, 1.3),
        ("impact_02_heavy_crush.mp3", 1.35, 220.0, 125.0, 28.0, 2.6, 0.84, 0.68, 11.5, 10.5, 0.0, 1.7),
        ("impact_03_quick_jab.mp3",   0.72, 410.0, 170.0, 44.0, 5.8, 0.60, 0.38, 7.5,  7.5, -2.5, 0.9),
        ("impact_04_ground_slam.mp3", 2.10, 165.0, 115.0, 25.0, 1.5, 0.92, 0.85, 12.0, 10.0, 0.0, 2.5),
    ]

    for name, dur, m_hz, s_hi, s_lo, s_dec, room, r_mix, bass_db, drv, gain, tail in impacts:
        n = int(SR * dur)
        ts = np.arange(n, dtype=np.float64) / SR

        # Резкий жёсткий щелчок удара (первые 25 мс)
        crack = bp_filter(rng.standard_normal(n), 600.0, 7500.0) * np.exp(-ts * 55.0)
        # Многотонный стальной корпус
        steel = metal_clang(n, m_hz, 5.5, rng)
        # Провал саб-баса
        sub = sub_drop(n, s_hi, s_lo, drop_rate=14.0, decay_rate=s_dec)
        # Грохот крошащегося бетона/обломков
        debris = lp_filter(pink_noise(n, rng), 900.0) * np.exp(-ts * (s_dec * 1.15))

        # Для слэма добавляем повторные мелкие камешки/осколки на хвосте
        if "slam" in name:
            rubble = electric_crackle(n, density=35.0, rng=rng)
            rubble = lp_filter(rubble, 2200.0) * np.exp(-ts * 1.1) * 0.45
            debris += rubble

        sig = crack * 0.85 + steel * 0.62 + sub * 1.05 + debris * 0.72
        save_mono_mp3(
            sig, os.path.join(d, name),
            room_size=room, reverb_mix=r_mix, reverb_lpf=2200.0,
            bass_db=bass_db, drive_db=drv, tail_sec=tail, out_gain_db=gain,
            mid_boost=(650.0, 3.0),
        )


# ==============================================================================
# 10_mech_body — ШАГИ, ВЫДОХ ПАРА (ПЕРЕГРЕВ), ГИДРАВЛИКА
# ==============================================================================

def build_10_mech_body(rng: np.random.Generator):
    d = os.path.join(BASE_DIR, "10_mech_body")
    print("\n[10_mech_body]")

    # 1-3. Три "подходящих" тяжёлых шага (небольшой сдвиг тона и массы, чтобы не приедались)
    steps = [
        ("step_01_heavy.mp3", 0.78, 195.0, 95.0, 32.0, -1.5),
        ("step_02_heavy.mp3", 0.74, 225.0, 105.0, 35.0, -2.0),
        ("step_03_heavy.mp3", 0.85, 175.0, 88.0, 30.0, -1.0),
    ]
    for name, dur, m_hz, s_hi, s_lo, gain in steps:
        n = int(SR * dur)
        ts = np.arange(n, dtype=np.float64) / SR
        # Лёгкий пред-лязг сервопривода за 55 мс до касания земли
        hit_idx = int(SR * 0.055)
        sig = np.zeros(n, dtype=np.float64)

        pre_t = np.linspace(0.0, 1.0, hit_idx)
        servo = sweep_bp(pink_noise(hit_idx, rng), 380.0 + 340.0 * pre_t, np.full(hit_idx, 12.0))
        sig[:hit_idx] += servo * np.sin(np.pi * pre_t) * 0.30

        rem = n - hit_idx
        rt = np.arange(rem, dtype=np.float64) / SR
        thud = sub_drop(rem, s_hi, s_lo, drop_rate=16.0, decay_rate=6.5)
        clank = metal_clang(rem, m_hz, 11.0, rng) * 0.48
        gravel = lp_filter(pink_noise(rem, rng), 1100.0) * np.exp(-rt * 11.0) * 0.55
        sig[hit_idx:] += thud * 1.0 + clank + gravel

        save_mono_mp3(
            sig, os.path.join(d, name),
            room_size=0.68, reverb_mix=0.42, reverb_lpf=1600.0,
            bass_db=9.5, drive_db=6.0, tail_sec=0.85, out_gain_db=gain,
        )

    # 4. Тяжёлый пневматический выдох пара / противогаза (сброс давления после атаки)
    n = int(SR * 2.15)
    ts = np.arange(n, dtype=np.float64) / SR
    t = np.linspace(0.0, 1.0, n)

    # Щелчок клапана в самом начале
    valve = metal_clang(n, 520.0, 22.0, rng) * 0.50
    # Поток сжатого пара под давлением — спадает по частоте и плотности
    f_steam = 3400.0 * np.exp(-ts * 1.1) + 750.0
    steam_hi = sweep_bp(pink_noise(n, rng), f_steam, np.full(n, 2.2))
    steam_body = bp_filter(pink_noise(n, rng), 320.0, 2800.0)
    env_steam = (1.0 - np.exp(-ts * 28.0)) * np.exp(-ts * 1.55)
    # Падение оборотов турбины внутри корпуса
    spindown = sweep_bp(pink_noise(n, rng), 420.0 * np.exp(-ts * 1.4) + 70.0, np.full(n, 16.0))
    spindown *= env_steam * 0.55

    sig = valve + (steam_hi * 0.70 + steam_body * 0.45) * env_steam + spindown
    save_mono_mp3(
        sig, os.path.join(d, "vent_01_steam_exhale.mp3"),
        room_size=0.76, reverb_mix=0.50, reverb_lpf=3800.0,
        bass_db=5.5, drive_db=4.5, tail_sec=1.3, out_gain_db=-1.5,
    )

    # 5. Блокировка тяжёлой руки / орудия (серво + стальной засов)
    n = int(SR * 0.68)
    ts = np.arange(n, dtype=np.float64) / SR
    lock_at = int(SR * 0.24)
    sig = np.zeros(n, dtype=np.float64)

    pt = np.linspace(0.0, 1.0, lock_at)
    whir = sweep_bp(pink_noise(lock_at, rng), 260.0 + 520.0 * pt, np.full(lock_at, 18.0))
    sig[:lock_at] += whir * np.sin(np.pi * pt) * 0.55

    rem = n - lock_at
    clunk = metal_clang(rem, 340.0, 13.0, rng) * 0.85
    thump = sub_drop(rem, 125.0, 42.0, drop_rate=22.0, decay_rate=10.0) * 0.80
    sig[lock_at:] += clunk + thump

    save_mono_mp3(
        sig, os.path.join(d, "servo_01_arm_lock.mp3"),
        room_size=0.60, reverb_mix=0.35, reverb_lpf=2600.0,
        bass_db=7.5, drive_db=6.5, tail_sec=0.75, out_gain_db=-1.5,
    )


def main():
    rng = np.random.default_rng(777)
    print("Собираю полный боевой пак Бастиона (MONO MP3, 44100 Гц)...")
    build_06_emp_blast(rng)
    build_07_shield(rng)
    build_08_combat_dash(rng)
    build_09_heavy_impact(rng)
    build_10_mech_body(rng)
    print(f"\nГотово! Все 5 папок лежат в {BASE_DIR}")


if __name__ == "__main__":
    main()