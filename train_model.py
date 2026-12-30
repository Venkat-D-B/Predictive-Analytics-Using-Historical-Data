import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("historical_sales.csv", parse_dates=["Date"])
df = df.dropna(subset=["Date", "Sales"]).drop_duplicates("Date").sort_values("Date")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Sales"])

data = df.copy()
data["DayOfWeek"] = data["Date"].dt.dayofweek
data["Day"] = data["Date"].dt.day
data["Month"] = data["Date"].dt.month
data["Quarter"] = data["Date"].dt.quarter
data["Year"] = data["Date"].dt.year
data["DayOfYear"] = data["Date"].dt.dayofyear
data["Lag_1"] = data["Sales"].shift(1)
data["Lag_7"] = data["Sales"].shift(7)
data["RollingMean_7"] = data["Sales"].shift(1).rolling(7).mean()
data = data.dropna().reset_index(drop=True)

features = ["DayOfWeek","Day","Month","Quarter","Year","DayOfYear","Lag_1","Lag_7","RollingMean_7"]
split = int(len(data) * 0.80)
train, test = data.iloc[:split], data.iloc[split:]
model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2, n_jobs=-1)
model.fit(train[features], train["Sales"])
pred = model.predict(test[features])

mae = mean_absolute_error(test["Sales"], pred)
rmse = np.sqrt(mean_squared_error(test["Sales"], pred))
r2 = r2_score(test["Sales"], pred)
print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")

out = test[["Date","Sales"]].copy()
out["PredictedSales"] = np.round(pred, 2)
out.to_csv("test_predictions.csv", index=False)

plt.figure(figsize=(11,5))
plt.plot(out["Date"], out["Sales"], label="Actual")
plt.plot(out["Date"], out["PredictedSales"], label="Predicted")
plt.title("Actual vs Predicted Daily Sales")
plt.xlabel("Date"); plt.ylabel("Sales"); plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=160); plt.show()

history = list(df["Sales"].astype(float))
future_dates = pd.date_range(df["Date"].max() + pd.Timedelta(days=1), periods=30, freq="D")
future = []
for date in future_dates:
    row = {"DayOfWeek":date.dayofweek,"Day":date.day,"Month":date.month,
           "Quarter":date.quarter,"Year":date.year,"DayOfYear":date.dayofyear,
           "Lag_1":history[-1],"Lag_7":history[-7],
           "RollingMean_7":float(np.mean(history[-7:]))}
    value = float(model.predict(pd.DataFrame([row])[features])[0])
    future.append({"Date":date,"PredictedSales":round(value,2)})
    history.append(value)
pd.DataFrame(future).to_csv("next_30_days_forecast.csv", index=False)
print("Saved test_predictions.csv and next_30_days_forecast.csv")
