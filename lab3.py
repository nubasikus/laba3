"""ЛР 3, вариант 06 «Аэропорт» (NOIZEUS, папка airport).

Запуск из папки проекта:  python lab3.py
Исходные WAV в dataset/ не изменяются; все результаты пишутся в results/.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / 'dataset'
OUT = BASE / 'results'
FIG = OUT / 'figures'
AUDIO = OUT / 'audio'

NOISE = 'airport'
IDS = ('sp01', 'sp02', 'sp03')          # выбранные фразы для подробного анализа
LEVELS = (0, 5, 10, 15)                 # номинальные SNR, дБ
BANDS = ((0, 150), (150, 500), (500, 1000), (1000, 2000), (2000, 4000))

# Параметры единственного фильтра (этап 4)
STOP_BAND = (500, 1000)                 # полоса подавления, Гц
ORDER = 4                               # порядок прототипа Баттерворта
FILTER_TEXT = 'Баттерворт, режекторный 500–1000 Гц, N=4, sosfiltfilt'

FULL_SCALE = 32767 / 32768              # максимум PCM-16 после чтения в float
BITS = {'PCM_U8': 8, 'PCM_16': 16, 'PCM_24': 24, 'PCM_32': 32, 'FLOAT': 32, 'DOUBLE': 64}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})


# ---------- вспомогательные функции ----------

def read(path):
    x, fs = sf.read(path, dtype='float64')
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(f'Ожидался конечный моносигнал: {path}')
    return x, int(fs)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def snr(clean, test):
    """SNR = 10·lg(Σclean² / Σ(clean − test)²), дБ."""
    return float(10 * np.log10(np.sum(clean ** 2) / np.sum((clean - test) ** 2)))


def lag_by_xcorr(x, ref):
    """Сдвиг x относительно ref (в отсчётах) по максимуму взаимной корреляции."""
    corr = signal.correlate(x, ref, mode='full', method='fft')
    return int(np.argmax(corr) - (len(ref) - 1))


def clipped(x):
    """Число отсчётов на границе шкалы PCM-16."""
    return int(np.sum((x >= FULL_SCALE) | (x <= -1.0)))


def fft_db(x, fs):
    """Односторонний амплитудный спектр с окном Ханна, дБFS."""
    w = signal.windows.hann(len(x), sym=False)
    a = np.abs(np.fft.rfft(x * w)) * 2 / np.sum(w)
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(np.maximum(a, 1e-10))


def psd_db(x, fs):
    """Спектральная плотность мощности методом Уэлча, дБ/Гц."""
    f, p = signal.welch(x, fs, nperseg=512)
    return f, 10 * np.log10(np.maximum(p, 1e-14))


def spectrogram(ax, x, fs):
    f, t, p = signal.spectrogram(x, fs, window='hann', nperseg=256, noverlap=192)
    im = ax.pcolormesh(t, f, 10 * np.log10(np.maximum(p, 1e-14)),
                       shading='auto', vmin=-100, vmax=-30, cmap='magma')
    ax.set_ylim(0, fs / 2)
    return im


def save(fig, name):
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def check_manifest(files):
    """Сверка размера и Git SHA-1 исходных WAV с download_manifest.csv."""
    path = DATA / 'download_manifest.csv'
    if not path.is_file():
        return False
    man = pd.read_csv(path, encoding='utf-8-sig').set_index('local_path')
    for p in files:
        rel = p.relative_to(DATA).as_posix()
        data = p.read_bytes()
        sha = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
        if rel not in man.index or len(data) != man.at[rel, 'source_size_bytes'] \
                or sha != man.at[rel, 'source_sha1_git']:
            raise ValueError(f'Файл не совпадает с манифестом загрузки: {rel}')
    return True


# ---------- основной конвейер ----------

def main():
    for d in (FIG, AUDIO):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob('*.*'):
            old.unlink()

    # Этап 1. Проверка всех 150 WAV
    files = sorted((DATA / 'clean').glob('*.wav'))
    for level in LEVELS:
        files += sorted((DATA / 'noisy' / NOISE / f'{level}dB').glob('*.wav'))
    if len(files) != 150:
        raise ValueError(f'Ожидалось 150 WAV, найдено {len(files)}')
    manifest_ok = check_manifest(files)

    records, clean, noisy = [], {}, {}
    for path in files:
        x, fs = read(path)
        info = sf.info(path)
        kind = 'clean' if path.parent.name == 'clean' else 'noisy'
        level = None if kind == 'clean' else int(path.parent.name[:-2])
        ident = path.stem[:4]
        peak = float(np.max(np.abs(x)))
        records.append(dict(
            name=path.name, path=path.relative_to(DATA).as_posix(), kind=kind,
            phrase=ident, nominal_snr_db=level, samples=len(x),
            duration_s=round(len(x) / fs, 4), sample_rate_hz=fs,
            channels=info.channels, bit_depth=BITS[info.subtype],
            amplitude_min=float(x.min()), amplitude_max=float(x.max()),
            peak=peak, peak_dbfs=20 * np.log10(peak), rms=rms(x),
            rms_dbfs=20 * np.log10(rms(x)), manifest_ok=manifest_ok))
        if kind == 'clean':
            clean[ident] = (x, fs)
        else:
            noisy[ident, level] = (x, fs)

    if sorted(clean) != [f'sp{i:02}' for i in range(1, 31)]:
        raise ValueError('Чистые записи должны быть sp01–sp30')
    if set(noisy) != {(i, lv) for i in clean for lv in LEVELS}:
        raise ValueError('Не для всех sp01–sp30 есть четыре зашумлённые версии')
    pd.DataFrame(records).to_csv(OUT / 'files_150.csv', index=False, encoding='utf-8-sig')

    # Этап 3. SNR и спектр помехи для всех 120 пар
    pairs, bands = [], []
    for (ident, level), (x, fs) in sorted(noisy.items()):
        c, cfs = clean[ident]
        if fs != cfs or len(x) != len(c):
            raise ValueError(f'Пара {ident}/{level} дБ: различаются fs или длина')
        lag = lag_by_xcorr(x, c)
        if lag != 0:
            raise ValueError(f'Пара {ident}/{level} дБ: задержка {lag} отсчётов')
        e = x - c                                   # помеха относительно эталона
        pairs.append(dict(phrase=ident, nominal_snr_db=level, samples=len(x),
                          lag_samples=lag, snr_db=snr(c, x),
                          noise_rms=rms(e), noise_rms_dbfs=20 * np.log10(rms(e))))
        f, pe = signal.welch(e, fs, nperseg=512)
        _, pc = signal.welch(c, fs, nperseg=512)
        for lo, hi in BANDS:
            m = (f >= lo) & ((f < hi) if hi < fs / 2 else (f <= hi))
            bands.append(dict(phrase=ident, nominal_snr_db=level, band_hz=f'{lo}–{hi}',
                              noise_energy_percent=100 * pe[m].sum() / pe.sum(),
                              clean_energy_percent=100 * pc[m].sum() / pc.sum()))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / 'snr_all_120.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(bands).to_csv(OUT / 'frequency_bands.csv', index=False, encoding='utf-8-sig')

    fs = 8000
    if any(v[1] != fs for v in list(clean.values()) + list(noisy.values())):
        raise ValueError('Ожидалась частота дискретизации 8000 Гц у всех файлов')

    # Средние спектры речи и помехи по всем 30 фразам
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout='constrained')
    f, pc = psd_db(np.concatenate([clean[i][0] for i in clean]), fs)
    ax.plot(f, pc, 'k', lw=1.4, label='Чистая речь')
    for level in LEVELS:
        e = np.concatenate([noisy[i, level][0] - clean[i][0] for i in clean])
        ax.plot(f, psd_db(e, fs)[1], lw=1, label=f'Помеха (noisy − clean), {level} дБ')
    ax.axvspan(*STOP_BAND, color='grey', alpha=0.15, label='Полоса 500–1000 Гц')
    ax.set(xlabel='Частота, Гц', ylabel='СПМ, дБ/Гц', xlim=(0, fs / 2), ylim=(-110, -45),
           title='Средняя СПМ речи и помехи по 30 фразам (Уэлч, 512 отсчётов)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    save(fig, 'noise_psd.png')

    # Этап 2. Осциллограмма, FFT и спектрограмма: чистая + 4 уровня SNR
    for ident in IDS:
        c = clean[ident][0]
        versions = [('Чистая речь', c)] + [(f'{lv} дБ', noisy[ident, lv][0]) for lv in LEVELS]
        lim = max(np.max(np.abs(v)) for _, v in versions) * 1.05
        t_end = len(c) / fs
        fig, axs = plt.subplots(5, 3, figsize=(8.3, 9.6), layout='constrained',
                                sharex='col')
        for row, (label, x) in enumerate(versions):
            axs[row, 0].plot(np.arange(len(x)) / fs, x, lw=0.4)
            axs[row, 0].set(xlim=(0, t_end), ylim=(-lim, lim), ylabel='Амплитуда, отн. ед.')
            axs[row, 0].text(0.02, 0.95, label, transform=axs[row, 0].transAxes, va='top',
                             fontweight='bold',
                             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            axs[row, 1].plot(*fft_db(x, fs), lw=0.4)
            axs[row, 1].set(xlim=(0, fs / 2), ylim=(-110, -10), ylabel='Амплитуда, дБFS')
            axs[row, 1].grid(alpha=0.3)
            im = spectrogram(axs[row, 2], x, fs)
            axs[row, 2].set_ylabel('Частота, Гц')
        axs[0, 0].set_title('Осциллограмма')
        axs[0, 1].set_title('Спектр FFT (окно Ханна)')
        axs[0, 2].set_title('Спектрограмма')
        axs[-1, 0].set_xlabel('Время, с')
        axs[-1, 1].set_xlabel('Частота, Гц')
        axs[-1, 2].set_xlabel('Время, с')
        fig.colorbar(im, ax=axs[:, 2], label='СПМ, дБ/Гц', shrink=0.5)
        save(fig, f'{ident}_analysis.png')

    # Этап 4. Фильтр и обработка 12 записей
    sos = signal.butter(ORDER, STOP_BAND, btype='bandstop', fs=fs, output='sos')
    f, h = signal.sosfreqz(sos, worN=4096, fs=fs)
    fig, ax = plt.subplots(figsize=(6.5, 2.6), layout='constrained')
    ax.plot(f, 40 * np.log10(np.maximum(np.abs(h), 1e-8)))   # |H|² — два прохода
    for edge in STOP_BAND:
        ax.axvline(edge, color='grey', ls='--', lw=0.8)
    ax.set(xlabel='Частота, Гц', ylabel='Коэффициент передачи, дБ', xlim=(0, fs / 2),
           ylim=(-100, 5), title='АЧХ режекторного фильтра с учётом двух проходов sosfiltfilt')
    ax.grid(alpha=0.3)
    save(fig, 'filter_response.png')

    experiments, filtered = [], {}
    for ident in IDS:
        c = clean[ident][0]
        for level in LEVELS:
            x = noisy[ident, level][0]
            y = signal.sosfiltfilt(sos, x)
            clip_y = clipped(y)
            if clip_y:
                raise ValueError(f'{ident}, {level} дБ: клиппинг после фильтра ({clip_y})')
            out = AUDIO / f'{ident}_airport_{level}dB_bandstop500-1000.wav'
            sf.write(out, y, fs, subtype='PCM_16')
            y, yfs = read(out)                       # SNR «после» — по сохранённому WAV
            if yfs != fs or len(y) != len(c) or lag_by_xcorr(y, c) != 0:
                raise ValueError(f'{out.name}: нарушено соответствие с эталоном')
            filtered[ident, level] = y
            before, after = snr(c, x), snr(c, y)
            delta = after - before
            for state, z, value in (('до', x, before), ('после', y, after)):
                experiments.append(dict(
                    phrase=ident, nominal_snr_db=level, state=state,
                    file=(f'noisy/{NOISE}/{level}dB/{ident}_{NOISE}_sn{level}.wav'
                          if state == 'до' else f'audio/{out.name}'),
                    filter='нет' if state == 'до' else FILTER_TEXT,
                    snr_db=value, delta_snr_db=None if state == 'до' else delta,
                    peak=float(np.max(np.abs(z))), clipped_samples=clipped(z),
                    comment='исходная запись' if state == 'до' else
                    ('улучшение: подавлено больше помехи, чем речи' if delta > 0 else
                     'ухудшение: в полосе удалено больше речи, чем помехи')))
    exp = pd.DataFrame(experiments)
    exp.to_csv(OUT / 'experiments_24.csv', index=False, encoding='utf-8-sig')

    # Этап 5. Сравнение спектров до/после (СПМ Уэлча)
    fig, axs = plt.subplots(4, 3, figsize=(8.3, 8.6), layout='constrained',
                            sharex=True, sharey=True)
    for row, level in enumerate(LEVELS):
        for col, ident in enumerate(IDS):
            ax = axs[row, col]
            c, x, y = clean[ident][0], noisy[ident, level][0], filtered[ident, level]
            ax.axvspan(*STOP_BAND, color='grey', alpha=0.15)
            ax.plot(*psd_db(x, fs), color='tab:orange', lw=1, label='До фильтра')
            ax.plot(*psd_db(y, fs), color='tab:blue', lw=1, label='После фильтра')
            ax.plot(*psd_db(c, fs), color='black', lw=0.9, ls='--', label='Чистая речь')
            d = snr(c, y) - snr(c, x)
            ax.set_title(f'{ident}, {level} дБ: ΔSNR = {d:+.2f} дБ'.replace('-', '−'))
            ax.set(xlim=(0, fs / 2), ylim=(-120, -40))
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel('СПМ, дБ/Гц')
            if row == len(LEVELS) - 1:
                ax.set_xlabel('Частота, Гц')
    axs[0, 0].legend(fontsize=7, loc='lower left')
    save(fig, 'filter_comparison.png')

    print(pairs.groupby('nominal_snr_db')[['snr_db', 'noise_rms_dbfs']].mean().round(3))
    print(exp[exp.state == 'после'][['phrase', 'nominal_snr_db', 'snr_db', 'delta_snr_db']]
          .round(3).to_string(index=False))
    print('Готово: 150 WAV проверено, 120 пар, 12 обработанных WAV, 24 строки эксперимента.')


if __name__ == '__main__':
    main()
