# Movies Revenue ML Pipeline (Airflow + MLflow)

Учебный ML-пайплайн на **Apache Airflow 3**, **Polars**, **scikit-learn** и **MLflow** для подготовки признаков по датасету `tmdb_5000_movies.csv` и обучения модели прогнозирования кассовых сборов фильмов (`revenue`).

## Пайплайн (`train_pipe`)

```text
data/raw/movie/tmdb_5000_movies.csv
        │
        ▼  clear_movies (dags/tasks/movies/preprocess.py)
Фильтрация + циклические признаки даты (sin/cos) + MultiLabelBinarizer (top-60)
        │  data/processed/movie/movies.csv
        ▼  train_movies (dags/tasks/movies/train_model.py)
StandardScaler + PowerTransformer + GridSearchCV(SGDRegressor, cv=3)
        │
        ├──► MLflow Tracking (параметры, RMSE/MAE/R², сигнатура модели)
        └──► Артефакты модели (data/output/movie/*.skops)
```

### Основные файлы

- [`dags/airflow_pipe.py`](dags/airflow_pipe.py) — DAG `train_pipe` с двумя задачами (`clear_movies >> train_movies`).
- [`dags/tasks/movies/preprocess.py`](dags/tasks/movies/preprocess.py) — очистка данных в `Polars`, извлечение `release_year` и тригонометрического кодирования месяца (`month_sin`, `month_cos`), `MultiLabelBinarizer` по top-60 компаниям, жанрам и странам производства.
- [`dags/tasks/movies/train_model.py`](dags/tasks/movies/train_model.py) — масштабирование признаков (`StandardScaler`), преобразование таргета (`PowerTransformer`), подбор гиперпараметров `SGDRegressor` через `GridSearchCV` и логирование результатов в **MLflow**.

## Стек

`Python` · `Apache Airflow 3` · `Polars` · `scikit-learn` · `MLflow` · `joblib`

## Конфигурация

По умолчанию пути к данным и трекингу вычисляются относительно корня репозитория (`./data` и `./mlruns`). При запуске внутри Airflow их можно переопределить через переменные окружения:

- `AIRFLOW_DATA_DIR` — корневая директория данных (по умолчанию `./data`);
- `MLFLOW_TRACKING_DIR` — директория хранения `mlruns` (по умолчанию `./mlruns`).
