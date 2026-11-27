import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1) Datanı oxu, mətn sütunlarını (cut, color, clarity) rəqəmə çevir
df = pd.get_dummies(pd.read_csv("data/diamonds.csv"), dtype=float)
X, y = df.drop(columns=["price"]), np.log(df["price"])

# 2) 80% təlim, 20% test (10,788 görünməmiş almaz)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# 3) İki modeli təlim et və müqayisə et
results = {}
for m in [LinearRegression(), HistGradientBoostingRegressor(random_state=42)]:
    p = m.fit(Xtr, ytr).predict(Xte)
    r2 = r2_score(yte, p)
    mae = mean_absolute_error(np.exp(yte), np.exp(p))
    results[type(m).__name__] = (r2, mae, p)
    print(f"{type(m).__name__:30s} R² {r2:.3f}  MAE ${mae:,.0f}")

# 4) Qrafik: real qiymət vs proqnoz (gradient boosting)
p = results["HistGradientBoostingRegressor"][2]
real, pred = np.exp(yte), np.exp(p)

plt.figure(figsize=(7, 6))
plt.scatter(real, pred, s=3, alpha=0.4, color="#e8590c")
lims = [real.min(), real.max()]
plt.plot(lims, lims, "k--", lw=1)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("real price ($)"); plt.ylabel("predicted ($)")
plt.title("10,788 unseen diamonds · gradient boosting")
plt.tight_layout()
plt.savefig("outputs/prices.png", dpi=150)
print("Qrafik saxlandı: outputs/prices.png")