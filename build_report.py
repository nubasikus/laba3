"""Сборка отчёта ЛР 3 (DOCX и PDF) по результатам lab3.py.

Запуск после lab3.py:  python build_report.py
PDF создаётся через LibreOffice (soffice); без него будет собран только DOCX.
"""
from pathlib import Path
import shutil
import subprocess

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results'
DOCX_PATH = OUT / 'Отчёт_ЛР3_Вариант6.docx'
PDF_PATH = OUT / 'Отчёт_ЛР3_Вариант6.pdf'
LEVELS = (0, 5, 10, 15)


def num(x, digits=2, sign=False):
    s = f'{x:+.{digits}f}' if sign else f'{x:.{digits}f}'
    return s.replace('.', ',').replace('-', '−')


def par(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, bold=False, size=None):
    p = doc.add_paragraph()
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.25)
    r = p.add_run(text)
    r.bold = bold
    if size:
        r.font.size = Pt(size)
    return p


def build():
    pairs = pd.read_csv(OUT / 'snr_all_120.csv', encoding='utf-8-sig')
    bands = pd.read_csv(OUT / 'frequency_bands.csv', encoding='utf-8-sig')
    exp = pd.read_csv(OUT / 'experiments_24.csv', encoding='utf-8-sig')

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2)
    sec.left_margin, sec.right_margin = Cm(2.5), Cm(1.5)
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(14)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.line_spacing = 1.5

    # Титульный лист
    for _ in range(5):
        doc.add_paragraph()
    par(doc, 'ОТЧЁТ', WD_ALIGN_PARAGRAPH.CENTER, False, True, 16)
    par(doc, 'по лабораторной работе № 3', WD_ALIGN_PARAGRAPH.CENTER, False)
    par(doc, '«Исследование и восстановление речевых записей с акустическими помехами»',
        WD_ALIGN_PARAGRAPH.CENTER, False)
    par(doc, 'Вариант 6 — «Аэропорт»', WD_ALIGN_PARAGRAPH.CENTER, False)
    for _ in range(4):
        doc.add_paragraph()
    par(doc, 'Выполнили студенты группы МТ-202:', WD_ALIGN_PARAGRAPH.RIGHT, False)
    for name in ('Кузнецова Владислава', 'Загоскин Никита', 'Вербицкая Арина',
                 'Попова Мария', 'Назарова Мария'):
        par(doc, name, WD_ALIGN_PARAGRAPH.RIGHT, False)
    for _ in range(4):
        doc.add_paragraph()
    par(doc, '2026', WD_ALIGN_PARAGRAPH.CENTER, False)

    # Оценка результата
    h = par(doc, 'Оценка результата фильтрации', WD_ALIGN_PARAGRAPH.CENTER, False, True)
    h.paragraph_format.page_break_before = True
    par(doc, 'Для обработки мы взяли фразы sp01, sp02 и sp03 с шумом аэропорта на уровнях '
             '0, 5, 10 и 15 дБ — всего 12 записей. К каждой применили режекторный фильтр '
             'Баттерворта 4-го порядка с полосой подавления 500–1000 Гц '
             '(scipy.signal.butter и sosfiltfilt).')
    par(doc, 'SNR считали относительно чистой записи той же фразы: '
             'SNR = 10·lg(Σclean² / Σ(clean − test)²), ΔSNR = SNRпосле − SNRдо. '
             'Длина и частота дискретизации у сравниваемых файлов совпадают, '
             'фильтр сдвиг по времени не вносит.')

    post = exp[exp.state == 'после'].set_index(['phrase', 'nominal_snr_db'])
    pre = exp[exp.state == 'до'].set_index(['phrase', 'nominal_snr_db'])
    cap = par(doc, 'Таблица 1 — SNR до и после фильтрации', WD_ALIGN_PARAGRAPH.LEFT, False)
    cap.paragraph_format.keep_with_next = True
    headers = ['Фраза', 'Шум, дБ', 'SNR до, дБ', 'SNR после, дБ', 'ΔSNR, дБ', 'Клиппинг']
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, text in enumerate(headers):
        t.rows[0].cells[j].text = text
    for (ph, lv), r in post.iterrows():
        clip = 'нет' if r.clipped_samples == 0 and pre.loc[(ph, lv)].clipped_samples == 0 else 'есть'
        values = [ph, lv, num(pre.loc[(ph, lv)].snr_db), num(r.snr_db),
                  num(r.delta_snr_db, sign=True), clip]
        cells = t.add_row().cells
        for j, v in enumerate(values):
            cells[j].text = str(v)
    for row in t.rows:
        for c in row.cells:
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            for r in p.runs:
                r.font.size = Pt(12)
                r.bold = row is t.rows[0]

    d = post.groupby(level='nominal_snr_db').delta_snr_db.mean()
    par(doc, '')
    par(doc, f'При 0 дБ SNR вырос в среднем на {num(d[0])} дБ, при 5 дБ — на {num(d[5])} дБ. '
             f'При 10 дБ SNR упал в среднем на {num(-d[10])} дБ, а при 15 дБ — на '
             f'{num(-d[15])} дБ. Клиппинга нет ни в одной записи: максимальный пик после '
             f'фильтра {num(post.peak.max(), 3)}, это меньше 1.')

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(OUT / 'figures' / 'filter_comparison.png'), width=Cm(16.5))
    par(doc, 'Рисунок 1 — Спектры до и после фильтрации и спектр чистой речи',
        WD_ALIGN_PARAGRAPH.CENTER, False, size=12)

    par(doc, 'На спектрах видно, что фильтр вырезает полосу 500–1000 Гц целиком, а остальные '
             'частоты не меняет. Вместе с шумом в этой полосе пропадает и часть речи. Когда '
             'шума много (0 и 5 дБ), фильтр убирает больше шума, чем речи, и SNR растёт. '
             'Когда шума мало (10 и 15 дБ), в этой полосе в основном речь, поэтому SNR '
             'падает, и тем сильнее, чем чище исходная запись.')
    par(doc, 'При прослушивании сравнивали обработанные файлы с исходными и с чистой записью. '
             'Шум после фильтра стал тише, но полностью не пропал, потому что он есть и на '
             'других частотах. Голос звучит иначе, чем в оригинале, так как часть речевых '
             'частот вырезана.')

    # Вывод
    allb = bands.groupby('band_hz', sort=False)[['noise_energy_percent',
                                                 'clean_energy_percent']].mean()
    noise_db = pairs.groupby('nominal_snr_db').noise_rms_dbfs.mean()
    step = (noise_db[0] - noise_db[15]) / 3
    h = par(doc, 'Вывод', WD_ALIGN_PARAGRAPH.CENTER, False, True)
    h.paragraph_format.keep_with_next = True
    par(doc, f'Уровень шума от папки к папке (0 → 5 → 10 → 15 дБ) снижается примерно на '
             f'{num(step, 0)} дБ, а характер шума остаётся тем же. Шум аэропорта занимает ту '
             'же полосу частот, что и речь, но больше всего его в полосе 500–1000 Гц.')
    par(doc, 'Режекторный фильтр 500–1000 Гц выбран потому, что в этой полосе находится около '
             f'{num(allb.loc["500–1000"].noise_energy_percent, 0)} % энергии шума и только '
             f'{num(allb.loc["500–1000"].clean_energy_percent, 0)} % энергии речи. '
             'Фильтры высоких или низких частот здесь не подходят: на краях спектра шума '
             'почти нет.')
    par(doc, 'Фильтр помогает для сильно зашумлённых записей 0 и 5 дБ — SNR вырос во всех '
             'шести случаях. Для записей 10 и 15 дБ он ухудшает сигнал, потому что удаляет '
             'больше речи, чем шума. Главное ограничение в том, что шум и речь находятся на '
             'одних и тех же частотах, поэтому простым частотным фильтром нельзя убрать шум, '
             'не задев речь.')

    doc.save(DOCX_PATH)


def to_pdf():
    exe = shutil.which('soffice') or shutil.which('libreoffice')
    if not exe:
        print('LibreOffice не найден: собран только DOCX.')
        return
    profile = (OUT / '.lo_profile').resolve()
    subprocess.run([exe, f'-env:UserInstallation={profile.as_uri()}', '--headless',
                    '--convert-to', 'pdf', '--outdir', str(OUT), str(DOCX_PATH)],
                   check=True, capture_output=True, timeout=180)
    shutil.rmtree(profile, ignore_errors=True)
    print(f'PDF:  {PDF_PATH}')


if __name__ == '__main__':
    build()
    print(f'DOCX: {DOCX_PATH}')
    to_pdf()
