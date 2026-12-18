# Согласованность локальных и глобальных объяснений моделей МО

Курсовая работа. Сравнение методов объяснения LIME, SHAP, Permutation Importance,
PDP и ALE: насколько глобальные закономерности модели соответствуют локальным
объяснениям и почему возникают расхождения.

## Материалы защиты

[Курсовая работа](reports/coursework.pdf) · [Презентация](presentation/presentation.pdf) · [Текст выступления и вопросы комиссии](presentation/speech.pdf)

Основной исходник курсовой — [coursework.tex](reports/coursework.tex).
Для редактирования доступны [слайды Beamer](presentation/presentation.tex)
и [текст выступления](presentation/speech.md).

## Результаты

Даже на чистом шуме у случайного леса средняя корреляция Спирмена между
рейтингами SHAP, LIME, PDP и ALE составила 0,74. С тестовой перестановочной
важностью эти рейтинги согласовывались слабо (0,04).

При прогнозе эмоциональности у градиентного бустинга локальный рейтинг SHAP
хорошо согласовывался с общим рейтингом SHAP (0,84), хотя среднее тестовое
R² составило −0,045. Согласие объяснений само по себе не подтверждает пользу
признаков для прогноза.

Для экстраверсии среднее тестовое R² трёх моделей лежало в диапазоне
от 0,070 до 0,083. При разделении участников по годам прохождения теста
перемешивание числа друзей ухудшало прогноз у всех трёх моделей.
Этот результат относится к исследованной выборке и не доказывает причинную связь.

## Сборка курсовой и презентации

Готовые PDF можно открыть без запуска экспериментов. Для сборки нужны
TeX Live с XeLaTeX, latexmk, поддержкой русского языка, fontspec и Beamer.
Для воспроизведения вёрстки установите PT Sans, Liberation Serif и Liberation Sans.
Команды из корня репозитория:

```bash
(cd reports && latexmk -xelatex -halt-on-error -outdir=build coursework.tex)
(cd presentation && latexmk -xelatex -halt-on-error -outdir=build presentation.tex)
```

Результаты появятся в `reports/build/coursework.pdf` и
`presentation/build/presentation.pdf`. Для автоматической пересборки
курсовой доступен `./reports/latex.sh --watch`. Скрипт выбирает pdfLaTeX
при наличии T2A, иначе XeLaTeX. Вёрстка может различаться.

[Версия Typst](reports/coursework.typ) сохранена как ранний черновик.
Команда `uv run --with typst python reports/build.py coursework` записывает
её в отдельный файл `reports/coursework_typst.pdf`.

## Установка

Нужен [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Запуск

Запустите JupyterLab из корня проекта и откройте нужный файл `.ipynb` в папке `notebooks/`.

```bash
uv run jupyter lab
```

## Структура

```
notebooks/                 эксперименты, по порядку
  01_first_look.ipynb          все пять методов на California Housing
  02_interaction_toy.ipynb     пример расхождения из-за взаимодействия признаков
  03_data_exploration.ipynb    исследование реальных данных
  04_framework_check.ipynb     проверка общего кода на синтетике, время методов
  05_hgb_interaction.ipynb     разбор: почему PI видит x1·x2 у бустинга, а SHAP нет
  06_e1_synthetic.ipynb        E1: синтетика при разном уровне сигнала
  07_e2_semisynthetic.ipynb    E2: полусинтетика на реальных признаках
  08_e2_report.ipynb           рисунки отчёта E2 и аддитивный контроль
  09_e3_real.ipynb             E3: реальные черты, перестановки и устойчивость
  10_e4_causes.ipynb           E4: разбор причин расхождений
src/xai_consistency/       общий код
  data.py                    кеш реальных данных и 34 признака
  synthetic.py               синтетика с известной истиной
  semisynthetic.py           истинная функция E2 на реальных признаках
  models.py                  Pipeline и модели Ridge, RF, HGB
  explain.py                 PI, PDP, ALE, SHAP, LIME в едином формате, нулевой эталон
  metrics.py                 метрики согласованности
tests/                     тесты генераторов, метрик и методов
data/                      локальные данные (не в git)
results/                   локальные таблицы и графики, выбранные PNG в git
reports/                   курсовая и промежуточные отчёты
presentation/              слайды и текст выступления
docs/                      литература, исследование данных, методика
```

Решения о настройках методов: [docs/methodology.md](docs/methodology.md).
Результаты E1: [docs/e1_results.md](docs/e1_results.md), E2: [docs/e2_results.md](docs/e2_results.md).
Таблицы и графики E3 строит [ноутбук 09](notebooks/09_e3_real.ipynb).

## Воспроизведение E3

Подготовьте локальный кеш признаков `data/exploration_table.csv.gz` ноутбуком 03.
Ноутбук 09 использует сохранённые агрегаты `results/e3_*.csv`, а недостающие
прогоны рассчитывает. Графики сохраняются в `results/figures/`.

```bash
uv run jupyter nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=-1 notebooks/09_e3_real.ipynb > /dev/null
```

Для проверки с сокращённым числом прогонов добавьте `E3_SMOKE=1` перед командой.
Для полного пересчёта задайте `E3_RECOMPUTE=1`.

## Воспроизведение E4

Откройте [ноутбук E4](notebooks/10_e4_causes.ipynb) с тем же локальным кешем
признаков, что и для E3. Ноутбук использует и сохраняет агрегаты `results/e4_*.csv`.

```bash
uv run jupyter nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=-1 notebooks/10_e4_causes.ipynb > /dev/null
```

Для прогона с сокращённым числом повторов задайте `E4_SMOKE=1`, для полного
пересчёта задайте `E4_RECOMPUTE=1`.

## Промежуточные отчёты

- [Отчёт 1 — данные и E1](reports/report1_data_e1.pdf), представлен 13 ноября 2026.
- [Отчёт 2 — полусинтетический эксперимент E2](reports/report2_e2.pdf), представлен 20 ноября 2026.
  Обновлён 23 ноября: уточнены сравнения методов и добавлен аддитивный контроль.

Исходники Typst и рисунки для сборки включены в репозиторий.

```bash
uv run --with typst python reports/build.py
```

Чтобы пересчитать рисунки E2, подготовьте локальный кеш признаков и агрегаты ноутбуков 06 и 07.
Затем запустите ноутбук 08 и сборку отчёта E2.

```bash
uv run jupyter nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=-1 notebooks/08_e2_report.ipynb > /dev/null
uv run --with typst python reports/build.py report2_e2
```

## Тесты

```bash
uv run pytest
```
