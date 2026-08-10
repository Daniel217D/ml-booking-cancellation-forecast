# Прогноз отмены бронирования (UrbanStay)

Сеть отелей UrbanStay: >30% отмен в последний момент, загрузка 60–70% вместо плановых 80%. Нужна ML-модель вероятности отмены и оценка её экономического эффекта.

Полное ТЗ: [Task.md](Task.md).

## Задача

1. Предсказать вероятность отмены брони (`booking_status`).
2. Оценить эффект модели: доля отмен, загрузка отелей, прирост дохода (IR).

Целевые показатели после внедрения: доля отмен **10%**, падение загрузки **≤8%**, относительный IR **≥50%**.

## Данные

Две таблицы из PostgreSQL (`hotel_bookings` ~35k, `hotel_reviews` ~25k), объединение по последнему отзыву до даты брони. Локальные CSV — в `data/`.

## Пайплайн (`main.ipynb`)

1. Загрузка → EDA → feature engineering (≥3 признака + TF-IDF по отзывам).
2. Модели: RandomForest, CatBoost, XGBoost; TimeSeriesSplit; Optuna по IR.
3. Калибровка, порог по IR, проверка стабильности на test.
4. Бизнес-метрики и выводы.

Основная метрика — **Incremental Revenue (IR)**, не accuracy/F1. Формулы — в [Task.md](Task.md).

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # credentials БД
```
