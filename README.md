# Predict a Price: Diamonds

Almazın qiymətini xüsusiyyətlərinə görə proqnozlaşdıran reqressiya layihəsi.

- Data: 53,940 almaz (seaborn diamonds)
- Modellər: Linear Regression vs HistGradientBoosting
- Nəticə: R² 0.971 → 0.992, orta xəta $472 → $281

## İşə salmaq

```
pip install -r requirements.txt
python prepare_data.py
python 01_prices.py
```

## Nəticə

![Nəticə](outputs/prices.png)