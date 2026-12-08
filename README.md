# ANN в neural retrieval

Итоговый проект курса «Рекомендательные системы», МФТИ, 2026. Егор Степашин, Кирилл Зорин.

Исследуем, сколько качества рекомендаций теряет приближённый поиск соседей (ANN) и что даёт взамен. На векторах двух моделей, обученных с нуля на MovieLens-32M, сравниваем точный поиск, HNSW, IVF-Flat и IVF-PQ: совпадение с точным поиском, качество рекомендаций, время на запрос и размер индекса.

- Отчёт: [`report/report.pdf`](report/report.pdf), тот же текст в Markdown — [`report/report.md`](report/report.md)
- Презентация: [`presentation.pdf`](presentation.pdf)

## Главное

Данные: MovieLens-32M, глобальный временной сплит — обучение на всём до 9 января 2022, тест на последнем положительном событии пользователя после порога; 5 000 тестовых пользователей, каталог 49 441 фильм.

| Модель | HitRate@10 | Точный поиск | Лучший индекс при 95% совпадения | Ускорение | Δ nDCG@10 [95% ДИ] |
|---|---:|---:|---|---:|---|
| SASRec | 9,9% | 1,96 мс | HNSW M=16, efSearch=64 (96,0%) | 4,4× | −0,0004 [−0,0013; +0,0004] |
| BPR-MF | 7,0% | 3,14 мс | IVF-Flat, nprobe=16 (97,2%) | 5,5× | +0,0001 [−0,0004; +0,0006] |

Бейзлайны (HitRate@10): DecayPop 8,1%, ALS 7,6%, Popularity 3,6%.

1. При 95% совпадения с точным top-10 ANN ускоряет поиск в 4,4–5,5 раза без измеримой потери качества.
2. HNSW и IVF-Flat почти равны; какой быстрее, зависит от модели и порога.
3. IVF-PQ в 17–30 раз меньше, но без пересчёта находит лишь 41–56% точного top-10.
4. Исключение просмотренного снижает точность индекса и замедляет поиск у пользователей с длинной историей.

## Структура

| Путь | Что там |
|---|---|
| `scripts/` | подготовка данных, обучение моделей, бейзлайны, ANN-бенчмарк, анализ |
| `tests/` | тесты протокола, метрик и анализа |
| `results/final_gts/` | итоговые результаты: сводки по всем 43 настройкам на модель, выбранные настройки, качество моделей, GPU, логи |
| `results/loo_v1/` | сводки первой версии с разбиением leave-one-out — только для сравнения в отчёте |
| `results/esci/`, `rerank/`, `gpu_exact/` | дополнительный эксперимент на товарном поиске Amazon ESCI |
| `analysis/` | сборка чисел и рисунков отчёта из результатов |
| `report/` | исходник отчёта (`report.tpl.tex`), сборка, рисунки |
| `docs/FINDINGS_GTS.md` | подробные числа сравнения двух протоколов |

Сырые предсказания по каждой настройке, векторы и веса моделей не лежат в git: они в архивах [релиза](../../releases) (см. ниже).

## Как воспроизвести

Окружение: Linux, Python 3.12. Полный список версий — `requirements-lock.txt` (с CUDA). Для части без GPU хватит `requirements-cpu.txt`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-cpu.txt
.venv/bin/python -m pytest -q tests
```

### ANN на сохранённых векторах (CPU)

Скачать из релиза `gts_data.zip` и распаковать в корень репозитория (появится `data/recsys_ml32m/gts_*`), затем:

```bash
bash scripts/run_final_ann.sh results/recheck        # 43 настройки на модель + анализ
bash scripts/run_final_ann.sh results/recheck gpu    # то же и точный поиск на GPU, если есть CUDA
```

### Полный пайплайн с обучением (GPU)

```bash
# данные: официальный архив, скрипт проверяет MD5 ratings.csv
curl -LO https://files.grouplens.org/datasets/movielens/ml-32m.zip && unzip ml-32m.zip -d data/ml32m
.venv/bin/python scripts/prepare_gts.py --ratings data/ml32m/ml-32m/ratings.csv --out data/recsys_ml32m/gts_source

# архитектура SASRec из репозитория авторов gSASRec (веса не используются)
git clone https://github.com/asash/gSASRec-pytorch.git external/gsasrec
git -C external/gsasrec checkout 7e350285fb4721377c96e20ace7c74bf19bea57b

S=data/recsys_ml32m/gts_source
.venv/bin/python scripts/train_sasrec_ml32m.py --source-data $S --query-records $S/query_records.json --out data/recsys_ml32m/gts_sasrec4 \
  --blocks 4 --dimension 128 --heads 2 --length 100 --dropout .2 --negatives 64 --batch-size 128 --epochs 30 --max-training-seconds 1200
.venv/bin/python scripts/train_twotower_large.py --source-data $S --query-records $S/query_records.json --out data/recsys_ml32m/gts_twotower_large \
  --dimension 256 --hidden 512 --batch 8192 --epochs 15 --max-training-seconds 900
.venv/bin/python scripts/gts_baselines.py --source $S --out results/final_gts/baselines --als --defer-test
```

Обучение останавливается до оценки на тесте. Экспорт векторов, оценка бейзлайнов, ANN-бенчмарк и анализ — в `scripts/finish_gts.sh`. Повторное обучение на GPU не обещает побитовой идентичности; сохранённые веса и векторы в релизе фиксируют измеренные модели.

### Отчёт

```bash
bash make_report.sh   # нужны XeLaTeX (fontspec, unicode-math, polyglossia, шрифты STIX Two) и pypandoc_binary
```

Скрипт собирает числа (`analysis/numbers.json`) и рисунки из `results/` и пересобирает `report/report.pdf` и `report/report.md`.

### ESCI

Векторы товаров — готовые эмбеддинги multilingual-e5-small из датасета `Qdrant/esci-products-multilingual-e5-small-embeddings`. Подготовка — `scripts/prepare_esci.py`, кодирование запросов — `scripts/encode_queries.py`, CPU-бенчмарк — `scripts/run_cpu.sh`, анализ — `scripts/analyze.py`, дополнительно `benchmark_gpu_exact.py` и `benchmark_rerank.py`. Подготовленные данные — `esci_data.zip` в релизе.

## Данные и лицензии

Производные данные MovieLens-32M (разбиение, векторы, веса) распространяются на условиях лицензии исходного датасета: только для исследований, без коммерческого использования, без заявлений об одобрении со стороны University of Minnesota и GroupLens. При использовании нужно сослаться на датасет:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19.

Полный текст лицензии — в [README датасета](https://files.grouplens.org/datasets/movielens/ml-32m-README.html).
