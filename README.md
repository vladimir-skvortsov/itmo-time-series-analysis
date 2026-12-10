# Прогнозирование продаж (классика + LightGBM + инференс)

Практические задания №1, №2 и №3 (итоговый проект) по курсу "Прикладной анализ временных рядов" (ИТМО).
Прогноз дневных продаж 15 товаров магазина `STORE_2` на неделю, месяц и квартал.

- Задание №1: Seasonal Naive, Holt-Winters, SARIMA, регрессия (тренд + Фурье + экзогенные).
- Задание №2: глобальный LightGBM с лагами и календарными признаками.
- Задание №3 (итоговый проект): класс `FinalSalesForecaster` (две лучшие модели: LightGBM и SARIMA) с сохранением и загрузкой предобученных моделей и программой `predict.py` для инференса без обучения.

## Структура

```
data/                         исходные CSV (продажи, календарь, цены)
models/store_2/               сохраненные предобученные модели (LightGBM + SARIMA)
src/sales_forecast/
  data.py                     загрузка, валидация, предобработка -> StoreDataset
  models.py                   классические модели (fit / predict / to_state / predict_from_history)
  features.py                 признаки для бустинга
  boosting.py                 LightGBMGlobalModel (fit / predict / to_state)
  metrics.py                  MAE, RMSE, WAPE, MASE
  plotting.py                 графики
  forecaster.py               SalesForecaster (лаба 1)
  modern_forecaster.py        ModernSalesForecaster (лаба 2)
  final_forecaster.py         FinalSalesForecaster (лаба 3)
predict.py                    CLI-программа инференса без обучения
tests/                        pytest
notebooks/report.ipynb        отчет по заданию №1
notebooks/report_modern.ipynb отчет по заданию №2
notebooks/report_final.ipynb  отчет по заданию №3 (итоговый проект)
```

## Запуск

```bash
pip install -r requirements.txt
pytest
flake8 src tests predict.py
jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb          # ~10 мин
jupyter nbconvert --to notebook --execute --inplace notebooks/report_modern.ipynb   # ~3 мин
jupyter nbconvert --to notebook --execute --inplace notebooks/report_final.ipynb    # ~8 мин
```

### Инференс без обучения (задание №3)

Прогноз в будущее (на неделю, месяц и квартал) на произвольном датасете той же схемы:

```bash
python predict.py --data-dir data --model-dir models/store_2 --output-dir predictions
```

Оценка предобученных моделей на отложенной выборке без переобучения (включая другой магазин):

```bash
python predict.py --data-dir data --model-dir models/store_2 --mode evaluate
python predict.py --data-dir data --model-dir models/store_2 --store-id STORE_1 --mode evaluate
```

Пример использования класса:

```python
from sales_forecast import FinalSalesForecaster

forecaster = FinalSalesForecaster(model_dir="models/store_2")
forecasts = forecaster.predict_dataset("data", horizon="quarter")
per_item, total, _ = forecaster.evaluate_dataset("data")
```
