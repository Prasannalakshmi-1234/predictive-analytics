import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
np.random.seed(42)
dates = pd.date_range(start="2026-01-01", periods=100)
values = np.linspace(10, 80, 100) + np.random.normal(0, 5, 100)
df = pd.DataFrame({"Date": dates, "Value": values})
df["Date"] = pd.to_datetime(df["Date"])
df["Day"] = (df["Date"] - df["Date"].min()).dt.days
X = df[["Day"]]
y = df["Value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
model = LinearRegression()
model.fit(X_train, y_train)
future_days = np.array([[i] for i in range(100, 130)])
future_dates = pd.date_range(start="2026-04-11", periods=30)
future_predictions = model.predict(future_days)
plt.figure(figsize=(10, 5))
plt.plot(df["Date"], df["Value"], label="Historical Data", color="blue")
plt.plot(future_dates, future_predictions, label="Future Forecast", color="green", linestyle="--")
plt.title("Predictive Analytics Task")
plt.legend()
plt.grid(True)
plt.show()
