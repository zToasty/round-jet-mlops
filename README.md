# round-jet-mlops

MLOps-пайплайн для восстановления профилей средних компонент скорости (`U`, `V`) и среднеквадратичных пульсаций (`RMSU`, `RMSV`) свободной круглой струи по данным лазерной доплеровской анемометрии (LDA). Проект объединяет data-driven модель `MultiTaskMLP` с PyTorch Lightning, Hydra, MLflow Tracking, DVC и научной визуализацией.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![Lightning 2.6.6](https://img.shields.io/badge/Lightning-2.6.6-792EE5?logo=lightning&logoColor=white)
![Hydra 1.3](https://img.shields.io/badge/Hydra-1.3-1B8FCE)
![MLflow 3.x](https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white)
![DVC 3.x](https://img.shields.io/badge/DVC-3.x-13ADC7?logo=dvc&logoColor=white)
![uv 0.12](https://img.shields.io/badge/uv-0.12-DE5FE9)

## Содержание

[Визуальный обзор](#визуальный-обзор) · [Быстрый старт](#быстрый-старт) · [Постановка задачи](#постановка-задачи) · [Экспериментальный датасет](#экспериментальный-датасет) · [Архитектура модели](#архитектура-модели) · [Функция потерь](#функция-потерь) · [MLOps-пайплайн](#mlops-пайплайн) · [Структура проекта](#структура-проекта) · [Установка](#установка) · [Версионирование датасета (DVC)](#версионирование-датасета-dvc) · [Обучение](#обучение) · [Подбор гиперпараметров (Hydra Multirun)](#подбор-гиперпараметров-hydra-multirun) · [Отслеживание экспериментов (MLflow)](#отслеживание-экспериментов-mlflow) · [Инференс](#инференс) · [Оценка качества](#оценка-качества) · [Визуализация](#визуализация) · [Результаты экспериментов](#результаты-экспериментов) · [Разработка и тестирование](#разработка-и-тестирование) · [Ограничения](#ограничения)

## Визуальный обзор

![Предсказанные поля течения при Re = 5500](reports/figures/fields_Re5500.png)

*Предсказанные моделью поля `U`, `V`, `RMSU` и `RMSV` для `Re = 5500` из выбранного запуска Softplus / вес RMS 0.5 (`best.ckpt`, лучший шаг 10100). Замаскированная область лежит вне измеренной зоны, интерполированной по обучающим сечениям.*

<details>
<summary>История обучения и дополнительные рисунки результатов</summary>

![История обучения](reports/figures/training_history.png)

![Предсказанные поля течения при Re = 11000](reports/figures/fields_Re11000.png)

![Валидационные профили средней скорости при Re = 11000](reports/figures/validation_mean_Re11000.png)

![Валидационные профили RMS при Re = 11000](reports/figures/validation_rms_Re11000.png)

</details>

## Быстрый старт

Выберите один extra окружения (`gpu` в этом примере; для машин только с CPU используйте `cpu` и `training.accelerator=cpu`) и используйте его в командах ниже.

```bash
uv sync --locked --extra gpu
```

```bash
uv run --no-sync dvc pull data/processed/1jet/profile_statistics.csv.dvc
```

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1
```

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

`dvc pull` требует доступа к настроенному remote с датасетом. После запуска MLflow UI будет доступен по адресу `http://127.0.0.1:5000`.

## Постановка задачи

Цель — восстановить четыре статистические характеристики свободной круглой струи при двух числах Рейнольдса:

- средняя осевая скорость `U`;
- средняя поперечная скорость `V`;
- среднеквадратичная пульсация осевой скорости `RMSU`;
- среднеквадратичная пульсация поперечной скорости `RMSV`.

Модель принимает координаты точки `(x/D, h/D, Re/Re_ref)` и предсказывает четыре физические величины в м/с в произвольных точках входной области. Средние компоненты и пульсации обучаются совместно, а валидация выполняется на полностью отложенных измерительных сечениях (`h = 10` и `h = 100` мм). Модель является чисто data-driven нейросетью; физические определяющие уравнения и physics-informed ограничения не используются.

## Экспериментальный датасет

Экспериментальный датасет хранится в `data/processed/1jet/profile_statistics.csv` и версионируется с помощью DVC.

| Свойство | Значение |
|---|---|
| Измерения | Профили по сечениям (LDA) |
| Числа Рейнольдса | 5500, 11000 |
| Сечения `h`, мм | 2, 10, 20, 50, 100, 150, 200, 240 |
| Всего точек | 1111 |
| Обучающие точки | 900 |
| Валидационные точки | 211 |
| Обучающие сечения | 2, 20, 50, 150, 200, 240 мм |
| Валидационные сечения | 10, 100 мм |
| Обязательные столбцы | `Re`, `h_mm`, `x_D`, `U`, `V`, `RMSU`, `RMSV` |

Загружаемый CSV также содержит служебные столбцы с происхождением данных и вспомогательные величины (`assymU`, `assymV`, `neravU`, `neravV`, `TKE`, `anisotropy`, `source_book`, `source_sheet`, `source_row`); модель использует только семь обязательных столбцов, перечисленных выше.

Входные координаты и целевые величины обезразмериваются с помощью фиксированных характерных масштабов, восстанавливаемых из checkpoint:

- `X = x_D`;
- `Z = h_mm / diameter_mm` при `diameter_mm = 9.5`;
- `R = Re / re_ref` при `re_ref = 5500`;
- целевые значения скоростей при обучении делятся на `velocity_scale = 10.0` м/с и умножаются обратно на `10.0` при инференсе и расчёте метрик.

Датасет не опубликован в этом репозитории. Для `dvc pull` нужен доступ к настроенному DVC-хранилищу (remote); в Git отслеживаются только `.dvc`-файл с метаданными и контрольная сумма данных. SHA-256 датасета сохраняется в параметрах MLflow для каждого запуска.

## Архитектура модели

`MultiTaskJetMLP` реализована в `src/round_jet_mlops/model.py` и настраивается в `configs/model/multitask.yaml`.

| Компонент | Конфигурация |
|---|---|
| Вход | 3 признака: `(x/D, h/D, Re/Re_ref)` |
| Входной блок | `3 → 16 → 64`, активация из конфигурации |
| Остаточный блок | `64 → 64 → 64`, `y = F(x) + x` |
| Голова mean | `64 → 32 → 2`, выходная активация identity |
| Голова rms | `64 → 32 → 2`, выходная активация Softplus |
| Активация по умолчанию | `tanh` |
| Поддерживаемые активации | `tanh`, `relu`, `silu`, `gelu`, `softplus` |
| Точность | `float64` |
| Обучаемых параметров (конфигурация по умолчанию) | 13,764 |

Голова mean предсказывает `(u, v)` без ограничений на знак. Голова rms предсказывает `(rms_u, rms_v)` и обеспечивает неотрицательность с помощью Softplus. Обе головы используют общий входной и остаточный backbone. Архитектура и параметры нормализации сохраняются в каждом Lightning checkpoint и восстанавливаются при инференсе.

## Функция потерь

Для каждого числа Рейнольдса `r` и каждой группы задач `g ∈ {mean, rms}` безразмерная MSE по компонентам нормируется на дисперсию целевой величины, вычисленную по обучающей выборке, и суммируется по двум компонентам:

$$
\mathcal{L}_{g} = \frac{1}{|\mathcal{R}|}\sum_{r \in \mathcal{R}}\sum_{j=1}^{2}
\frac{\frac{1}{N_r}\sum_{i=1}^{N_r}\left(\hat{y}^{(r)}_{g,ij} - y^{(r)}_{g,ij}\right)^2}{s^{(r)}_{g,j}}
$$

где дисперсия вычисляется только по обучающей выборке с делителем `N_r`:

$$
s^{(r)}_{g,j} = \frac{1}{N_r}\sum_{i=1}^{N_r}\left(y^{(r)}_{g,ij} - \bar{y}^{(r)}_{g,j}\right)^2
$$

Итоговая многозадачная цель:

$$
\mathcal{L}_{\mathrm{total}} = w_{\mathrm{mean}}\mathcal{L}_{\mathrm{mean}} + w_{\mathrm{rms}}\mathcal{L}_{\mathrm{rms}}
$$

Веса по умолчанию — `w_mean = 1.0`, `w_rms = 1.0`. Реализованы только задачи `mean` и `rms`; каждое число Рейнольдса вносит равный вклад, а один шаг оптимизатора использует полный обучающий батч из 900 точек. Масштабы дисперсий вычисляются исключительно по обучающей выборке и сохраняются в checkpoint. Взвешенные значения полной функции потерь не стоит напрямую сравнивать между запусками с разными весами RMS; для сравнения конфигураций используются validation MAE, RMSE и R².

## MLOps-пайплайн

```mermaid
flowchart TB
    DATA["Датасет LDA"] --> DVC["Версионирование DVC"]
    DATA --> DM["DataModule<br/>split, масштабы"]
    DM --> TRAIN["Обучение Lightning"]
    TRAIN --> CKPT["Чекпоинты<br/>история"]
    TRAIN -.-> MLF["MLflow Tracking"]
    CKPT --> EVAL["Автооценка"]
    EVAL --> METRICS["CSV метрик"]
    EVAL -.-> MLF
    CKPT --> VIZ["Автовизуализация"]
    VIZ --> FIGS["Графики"]
    FIGS -.-> MLF
    CKPT --> PRED["Инференс CLI"]
    METRICS -.-> MLF
```

## Структура проекта

```text
round-jet-mlops/
├── configs/
│   ├── config.yaml
│   ├── data/round_jet.yaml
│   ├── loss/normalized.yaml
│   ├── model/multitask.yaml
│   ├── training/default.yaml
│   ├── tracking/mlflow.yaml
│   ├── evaluation/default.yaml
│   ├── visualization/default.yaml
│   ├── predict.yaml
│   ├── evaluate.yaml
│   └── visualize.yaml
├── data/
│   └── processed/1jet/
│       ├── profile_statistics.csv
│       └── profile_statistics.csv.dvc
├── reports/figures/
│   ├── training_history.png
│   ├── fields_Re5500.png
│   ├── fields_Re11000.png
│   ├── validation_mean_Re11000.png
│   └── validation_rms_Re11000.png
├── src/round_jet_mlops/
│   ├── data.py
│   ├── model.py
│   ├── losses.py
│   ├── callbacks.py
│   ├── tracking.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── plotting/
│       ├── style.py
│       ├── history.py
│       ├── profiles.py
│       └── fields.py
├── tests/
├── .dvc/
├── .dvcignore
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

Сгенерированные результаты обучения в `outputs/` и локальное MLflow-хранилище в `mlruns/` исключены из Git.

## Установка

Требования: Python 3.12 (зафиксирован в `.python-version`) и `uv`. Extras `cpu` и `gpu` взаимоисключающие, поскольку устанавливают разные сборки PyTorch; один и тот же `uv.lock` покрывает оба варианта. Выберите один extra и используйте его последовательно в командах `uv run --extra ...`; не синхронизируйте оба extra в одном окружении.

Установка CPU:

```bash
uv sync --locked --extra cpu
```

Установка GPU (NVIDIA, `torch 2.15.0+cu134`, сборка CUDA 13.4; требуется совместимый драйвер NVIDIA):

```bash
uv sync --locked --extra gpu
```

Проверка CPU-окружения:

```bash
uv run --extra cpu python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Проверка GPU-окружения:

```bash
uv run --extra gpu python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
```

Инструменты разработки (`pytest`, `ruff`, `pre-commit`) устанавливаются из группы зависимостей `dev` командой `uv sync`.

## Версионирование датасета (DVC)

DVC отслеживает `data/processed/1jet/profile_statistics.csv` через файл метаданных `data/processed/1jet/profile_statistics.csv.dvc`. Сам CSV игнорируется Git, а `.dvc`-файл отслеживается. Локальный remote `local-storage` настроен как default remote в `.dvc/config.local`, который не коммитится в Git.

Экспериментальный датасет не опубликован. Чтобы восстановить его на другой машине, настройте доступ к хранилищу и выполните:

```bash
uv run --no-sync dvc remote add --local -d local-storage path/to/dvc-storage
```

```bash
uv run --no-sync dvc pull data/processed/1jet/profile_statistics.csv.dvc
```

Полезные проверки:

```bash
uv run --no-sync dvc status
```

```bash
uv run --no-sync dvc status -c
```

```bash
uv run --no-sync dvc remote list
```

```bash
uv run --no-sync dvc push
```

Локальный DVC-кеш и `.dvc/config.local` игнорируются Git; отслеживаются только метаданные DVC и конфигурация, предназначенная для версионирования.

## Обучение

Обучение использует PyTorch Lightning с автоматической оптимизацией, полнобатчевым обучением по всем числам Рейнольдса, точностью `float64`, Adam, seed 42, 20000 шагов оптимизатора по умолчанию, валидацией на шаге 0, каждые 100 шагов и на последнем шаге, best/last чекпоинтами, tqdm progress bar, автоматической оценкой и визуализацией. Все параметры управляются через Hydra.

Обучение на GPU по умолчанию:

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1
```

Пример выбранной конфигурации (Softplus, вес RMS 0.5):

```bash
uv run --extra gpu python -m round_jet_mlops.train training.accelerator=gpu training.devices=1 model.activation=softplus loss.weights.rms=0.5 training.seed=42 tracking.run_name=softplus_rms0.5_seed42
```

Короткое обучение на CPU без MLflow и визуализации:

```bash
uv run --extra cpu python -m round_jet_mlops.train training.n_steps=500 training.log_every=50 training.accelerator=cpu tracking.enabled=false evaluation.enabled=false visualization.enabled=false
```

Полезные переопределения параметров:

```bash
uv run --extra gpu python -m round_jet_mlops.train training.n_steps=1000 training.log_every=50 training.accelerator=gpu training.devices=1 evaluation.enabled=false visualization.enabled=false
```

Каждый запуск создаёт директорию с меткой времени в `outputs/`, содержащую `config.yaml`, `training_history.csv`, `model_architecture.txt`, `best.ckpt`, `last.ckpt` и, при включении, `evaluation/` и `figures/`.

## Подбор гиперпараметров (Hydra Multirun)

Hydra Multirun запускает по одному job на каждую комбинацию конфигурации; каждый job получает отдельную директорию запуска. Если `tracking.run_name` равно `null`, имя MLflow run формируется из конфигурации, например `tanh_rms1_seed42` или `softplus_rms0.5_seed42`.

```bash
uv run --extra gpu python -m round_jet_mlops.train -m model.activation=tanh,softplus,relu loss.weights.rms=0.5,1.0 training.n_steps=20000 training.accelerator=gpu training.devices=1
```

## Отслеживание экспериментов (MLflow)

MLflow Tracking настроен в `configs/tracking/mlflow.yaml` и использует локальную базу SQLite в `mlruns/mlflow.db` с артефактами в `mlruns/mlartifacts/`. Для обучения отдельный MLflow-сервер не требуется. Каждый запуск обучения создаёт ровно один MLflow run; успешные запуски завершаются со статусом `FINISHED`, неуспешные — со статусом `FAILED`.

Открыть локальный UI:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

После запуска UI доступен по адресу `http://127.0.0.1:5000`.

В MLflow сохраняются:

- параметры: архитектура, активация, размеры слоёв, число обучаемых параметров, оптимизатор, learning rate, seed, число шагов, веса потерь RMS/mean, числа Рейнольдса, обучающие и валидационные сечения, количество точек, параметры нормализации и масштабы дисперсий, dtype, устройство, версии Python/PyTorch/Lightning, Git commit/branch/признак изменений, SHA-256 датасета;
- метрики по шагам: `train_total`, `train_mean`, `train_rms`, `val_total`, `val_mean`, `val_rms`, `learning_rate`, `time_s`;
- итоговые метрики: `best_step`, `best_val_total`, `final_train_total`, `final_val_total`, `training_time_s`;
- метрики автоматической оценки: `train_*` и `val_*` MAE, RMSE и R² для `U`, `V`, `RMSU`, `RMSV`;
- артефакты: разрешённый `config.yaml`, `training_history.csv`, `model_architecture.txt`, `best.ckpt`, `last.ckpt`, `metrics.csv`, `metrics_summary.csv` и графики в `figures/{history,profiles,validation,fields,custom}`.

Исходные данные, CSV с истинными значениями предсказаний и локальная база MLflow не загружаются в Git и не сохраняются как артефакты MLflow. Отслеживание можно отключить через `tracking.enabled=false`.

## Инференс

`predict.py` загружает `MultiTaskLitModule` из Lightning checkpoint в режиме `eval()` с `float64` и `torch.inference_mode()`. Архитектура и параметры нормализации восстанавливаются из checkpoint. Checkpoint можно выбрать с помощью `best` (по умолчанию), `last` или явного пути.

Предсказание по всему экспериментальному датасету:

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=dataset inference.device=gpu
```

Предсказание по пользовательскому CSV, содержащему `Re`, `h_mm`, `x_D` (экспериментальные целевые значения не требуются):

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=csv inference.device=gpu inference.csv_path=path/to/points.csv inference.output_dir=outputs/inference_csv
```

Предсказание на сгенерированной сетке при `Re = 5500`, `h = 75` мм:

```bash
uv run --extra gpu python -m round_jet_mlops.predict inference.run_dir=outputs/your_run_directory inference.checkpoint=best inference.mode=grid inference.device=gpu inference.grid.re=5500 "inference.grid.h_mm=[75]" inference.grid.x_D_min=-1.0 inference.grid.x_D_max=1.0 inference.grid.n_points=200
```

Для выбора другого checkpoint используйте `inference.checkpoint=last` или `inference.checkpoint_path=path/to/checkpoint.ckpt`. CSV с предсказаниями содержат `Re`, `h_mm`, `x_D`, `U_pred`, `V_pred`, `RMSU_pred`, `RMSV_pred` в м/с. В режиме dataset дополнительно включаются `U_true`, `V_true`, `RMSU_true`, `RMSV_true` и `split` (`train`/`validation`). CLI предупреждает о неизвестных числах Рейнольдса и координатах вне обучающего диапазона.

## Оценка качества

Оценка вычисляет MAE, RMSE, R² и количество точек для каждой компоненты с группировкой по `split`, `Re`, `h_mm` и `component`, а также агрегированные метрики по `split` и `component`. При нулевой дисперсии целевой величины возвращается `R² = NaN`.

Оценка best и last checkpoint:

```bash
uv run --extra gpu python -m round_jet_mlops.evaluate inference.run_dir=outputs/your_run_directory inference.checkpoint=both inference.device=gpu
```

Результаты сохраняются в `evaluation/best/` и `evaluation/last/` (`predictions.csv`, `metrics.csv`, `metrics_summary.csv`); при оценке обоих checkpoint файл `evaluation/checkpoint_comparison.csv` содержит разности метрик. После обучения оценка best checkpoint автоматически выполняется при `evaluation.enabled=true` и записывает агрегированные метрики и CSV с метриками в существующий MLflow run. Отключается через `evaluation.enabled=false`.

## Визуализация

`visualize.py` строит научные графики Matplotlib по существующему запуску без повторного обучения. Он создаёт:

- `figures/history/training_history.png`;
- 8 профильных рисунков в `figures/profiles/` (сетка `2×4` для каждого `Re` и компоненты `U`, `V`, `RMSU`, `RMSV`);
- 4 validation-рисунка в `figures/validation/` (сетка `2×2` с MAE и RMSE);
- 2 карты полей в `figures/fields/` (сетка `2×2` с предсказанными полями, замаскированными вне измеренной области);
- 1 рисунок произвольного сечения в `figures/custom/` (по умолчанию `Re=5500`, `h=75` мм).

Самостоятельная визуализация:

```bash
uv run --extra gpu python -m round_jet_mlops.visualize inference.run_dir=outputs/your_run_directory visualization.checkpoint=best inference.device=gpu
```

Визуализация только выбранных категорий с сохранением в PDF и PNG:

```bash
uv run --extra gpu python -m round_jet_mlops.visualize inference.run_dir=outputs/your_run_directory visualization.checkpoint=last inference.device=gpu visualization.plot_profiles=false visualization.plot_validation=false visualization.plot_fields=false visualization.plot_custom_profile=false visualization.formats=[png,pdf]
```

Параметры сетки полей и произвольного сечения управляются через Hydra (`visualization.fields.n_h`, `visualization.fields.n_x`, `visualization.fields.batch_size`, `visualization.custom_profile.re`, `visualization.custom_profile.h_mm`, `visualization.custom_profile.n_points`). Графики, созданные после обучения, загружаются в существующий MLflow run с сохранением структуры каталогов при `visualization.log_artifacts=true`. Автоматическую визуализацию можно отключить через `visualization.enabled=false`.

## Результаты экспериментов

Были выполнены девять полных экспериментов по 20000 шагов с `seed = 42`, `mean weight = 1.0`, одинаковым разбиением данных (900 обучающих / 211 валидационных точек) и одинаковым SHA-256 датасета. Все результаты ниже получены для `best.ckpt`, выбранного по минимальному validation total loss, и приведены только на validation split.

| Активация | Вес RMS | Лучший шаг | MAE U, м/с | MAE V, м/с | MAE RMSU, м/с | MAE RMSV, м/с |
|---|---:|---:|---:|---:|---:|---:|
| Tanh | 0.5 | 9400 | 0.6256 | 0.0752 | 0.1127 | 0.0907 |
| Tanh | 1.0 | 4200 | 0.6128 | 0.0911 | 0.1576 | 0.1325 |
| Tanh | 2.0 | 17700 | 0.7482 | 0.0821 | 0.1021 | 0.1035 |
| Softplus | 0.5 | 10100 | **0.4928** | **0.0645** | 0.1030 | **0.0840** |
| Softplus | 1.0 | 9000 | 0.5583 | 0.0682 | **0.0920** | 0.1070 |
| Softplus | 2.0 | 6800 | 0.6293 | 0.0762 | 0.0953 | 0.0992 |
| GELU | 1.0 | 3700 | 0.6656 | 0.0888 | 0.1273 | 0.1092 |
| SiLU | 1.0 | 6700 | 0.6226 | 0.0968 | 0.1347 | 0.1352 |
| ReLU | 1.0 | 1400 | 1.0052 | 0.1150 | 0.2323 | 0.1583 |

Среди девяти конфигураций Softplus с весом RMS 0.5 показывает минимальную validation MAE для `U`, `V` и `RMSV`. Относительно Tanh с весом RMS 1.0 её validation MAE ниже примерно на 19.6% для `U`, 29.2% для `V`, 34.6% для `RMSU` и 36.6% для `RMSV`. Softplus с весом RMS 1.0 даёт минимальную validation MAE для `RMSU` (`0.0920` м/с). Эти выводы ограничены одним seed и текущим validation split.

Выбранная конфигурация — **Softplus, вес RMS = 0.5, seed = 42**, лучший шаг **10100**.

| Компонента | Validation MAE, м/с | Validation RMSE, м/с | Validation R² |
|---|---:|---:|---:|
| U | 0.4928 | 0.7653 | 0.9807 |
| V | 0.0645 | 0.0948 | 0.9349 |
| RMSU | 0.1030 | 0.1600 | 0.9466 |
| RMSV | 0.0840 | 0.1374 | 0.9193 |

Эти результаты получены при одном random seed и на section-wise validation split; они не отражают статистическую неопределённость по нескольким seed. Абсолютные значения взвешенной функции потерь не следует сравнивать между конфигурациями с разными весами RMS, поскольку веса меняют масштаб loss.

## Разработка и тестирование

Используйте тот же extra, что и при установке (ниже показан GPU), затем запустите тесты, линтеры и pre-commit hooks:

```bash
uv sync --locked --extra gpu
```

```bash
uv run --extra gpu pytest -q
```

```bash
uv run --extra gpu ruff check
```

```bash
uv run --extra gpu ruff format --check
```

```bash
uv run --extra gpu pre-commit run --all-files
```

Тесты покрывают загрузку и разбиение датасета, нормализацию и масштабы дисперсий, выходы модели и совместимость `state_dict`, значения loss и градиенты, обучение Lightning и checkpointing, логирование MLflow, режимы инференса, расчёт метрик, визуализацию и CLI/UX-поведение. Pre-commit запускает проверки и форматирование Ruff, проверки пробелов и конца файла, валидацию YAML/TOML и проверку больших файлов.

## Ограничения

- Датасет охватывает только `Re = 5500` и `Re = 11000` и перечисленные выше измеренные сечения. Интерполяция внутри диапазона чисел Рейнольдса `5500–11000` возможна, но прогнозы за пределами этого диапазона являются экстраполяцией; качество на неизвестных числах Рейнольдса экспериментально не проверялось. Предсказания вне измеренного диапазона координат только сопровождаются предупреждением.
- Все представленные эксперименты выполнены с одним seed (`42`); неопределённость по нескольким seed и независимые повторные эксперименты не оценивались.
- Валидация использует отложенные пространственные сечения (`h = 10` и `100` мм), а не отдельную серию измерений.
- Кривые обучения показывают увеличивающийся разрыв между train и validation; для дальнейшего использования следует брать `best.ckpt`, выбранный по validation loss, а не `last.ckpt`.
- R² не определён (`NaN`), если дисперсия целевой величины в валидационной группе равна нулю.
- Экспериментальный датасет не опубликован; для `dvc pull` требуется доступ к настроенному DVC remote (`local-storage`).
- MLflow использует локальное SQLite-хранилище и локальные артефакты, которые не коммитятся в Git.
