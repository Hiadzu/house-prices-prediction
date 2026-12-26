# House Prices Prediction

Проект по предсказанию стоимости жилья (регрессия) на датасете House Prices.

## Описание задачи

Цель — построить модель, которая предсказывает цену продажи дома (`SalePrice`) по его характеристикам: площади, качеству, году постройки, району и другим признакам.

## Этапы работы

1. **Анализ данных (EDA)**
   - Изучение пропусков
   - Корреляция числовых признаков с ценой
   - Влияние категориальных признаков на среднюю цену

2. **Отбор признаков**
   - Сильные числовые: `OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `1stFlrSF`, `FullBath`, `YearBuilt`, `YearRemodAdd`, `Fireplaces`, `TotRmsAbvGrd`
   - Сильные категориальные: `Neighborhood`, `ExterQual`, `KitchenQual`, `BsmtQual`, `GarageFinish`, `MSZoning`

3. **Предобработка**
   - Заполнение пропусков (мода для категориальных)
   - One-hot encoding категориальных признаков

4. **Обучение моделей**
   - Linear Regression (со StandardScaler)
   - Random Forest Regressor
   - CatBoost Regressor

5. **Оценка качества**
   - RMSE
   - MAE
   - R²
   - Визуализация: факт vs прогноз

## Результаты

| Модель                  | RMSE    | MAE     | R²    |
|-------------------------|---------|---------|-------|
| Linear Regression       | 32 621  | 19 768  | 0.861 |
| Random Forest           | 29 455  | 19 445  | 0.887 |
| **CatBoost**            | **26 038** | **16 953** | **0.912** |

Лучший результат показал **CatBoost**.

## Основные выводы

- Наиболее сильные признаки: общее качество дома (`OverallQual`) и жилая площадь (`GrLivArea`)
- Качество отделки (ExterQual, KitchenQual, BsmtQual) заметно влияет на цену
- Район (`Neighborhood`) — важный категориальный фактор
- Градиентный бустинг лучше улавливает нелинейные зависимости, чем линейная регрессия

## Используемые технологии

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- CatBoost

## Как запустить

```bash
pip install -r requirements.txt
jupyter notebook train.ipynb
