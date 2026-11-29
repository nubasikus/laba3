ЛАБОРАТОРНАЯ РАБОТА № 3 — ВАРИАНТ 06 «АЭРОПОРТ» (NOIZEUS, airport)

СОСТАВ
lab3.py              — код работы: проверка 150 WAV, графики, измерения,
                       режекторный фильтр, обработка 12 записей, SNR.
build_report.py      — сборка отчёта DOCX/PDF по результатам lab3.py.
download_dataset.py  — загрузчик данных из задания (не авторский код).
requirements.txt     — используемые библиотеки.
dataset/             — исходные данные: clean/ (30 WAV), noisy/airport/
                       0dB, 5dB, 10dB, 15dB (по 30 WAV), download_manifest.csv.

results/Отчёт_ЛР3_Вариант6.docx / .pdf — отчёт.
results/files_150.csv       — параметры всех 150 WAV.
results/snr_all_120.csv     — SNR и уровень помехи для всех 120 пар.
results/frequency_bands.csv — доли энергии помехи и речи по полосам частот.
results/experiments_24.csv  — 24 строки «до/после» для 12 обработанных записей.
results/audio/              — 12 WAV после фильтрации (оригиналы не изменяются).
results/figures/            — рисунки отчёта.

Выбранные фразы: sp01, sp02, sp03.
Фильтр: режекторный Баттерворта 500–1000 Гц, порядок 4, scipy.signal.sosfiltfilt.

ЗАПУСК (Python 3.11+)
1. python -m pip install -r requirements.txt
2. python lab3.py           — пересчитывает всё в results/
3. python build_report.py   — собирает отчёт (PDF — при установленном LibreOffice)

Данные уже включены. Скачать заново: python download_dataset.py
