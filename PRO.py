import csv
import numpy as np
import matplotlib.pyplot as plt


#MINIMAL ARIMA(1,1,1) MODEL

class Arima111:
    def __init__(self):
        self.phi = 0.5
        self.c = 0.0

    def difference(self, data):
        return np.diff(data)

    def fit(self, data):
        diff = self.difference(data)
        if len(diff) == 0:
            return

        mean = np.mean(diff)
        self.c = mean * (1 - self.phi)

        num, den = 0.0, 0.0
        for i in range(1, len(diff)):
            num += diff[i] * diff[i - 1]
            den += diff[i - 1] ** 2

        if den != 0:
            self.phi = num / den

    def forecast(self, data):
        diff = self.difference(data)
        last_diff = diff[-1]
        return data[-1] + (self.c + self.phi * last_diff)


def print_event(date, actual, expected, residual, label):
    print(
        f"{date:12} | "
        f"A:{actual:7.2f} | "
        f"E:{expected:7.2f} | "
        f"R:{residual:7.2f} | {label}"
    )


#LOADING CSV DATA

dates = []
prices = []

with open("price_data.csv", "r") as file:
    reader = csv.reader(file)
    next(reader)
    for row in reader:
        dates.append(row[0].strip())
        prices.append(float(row[1].split("#")[0]))

prices = np.array(prices)


#WALK-FORWARD ARIMA PREDICTION

model = Arima111()
expected = np.zeros(len(prices))
residuals = np.zeros(len(prices))

for t in range(3, len(prices)):
    history = prices[:t]
    model.fit(history)
    yhat = model.forecast(history)

    expected[t] = yhat
    residuals[t] = prices[t] - yhat


#ANOMALY DETECTION (SUDDEN HIKE & DROP - PERCENTILE)

upper_threshold = np.percentile(residuals[3:], 95)
lower_threshold = np.percentile(residuals[3:], 5)

spike_up = np.zeros(len(prices), dtype=bool)
spike_down = np.zeros(len(prices), dtype=bool)

print("\nDetected Price Anomalies:")
print("-" * 75)
print("Date         | Actual  | Expect. | Residual | Type")
print("-" * 75)

hike_count = 0
drop_count = 0

for i in range(3, len(prices)):
    if residuals[i] > upper_threshold:
        spike_up[i] = True
        hike_count += 1
        print_event(
            dates[i], prices[i], expected[i], residuals[i], "PRICE HIKE ↑"
        )

    elif residuals[i] < lower_threshold:
        spike_down[i] = True
        drop_count += 1
        print_event(
            dates[i], prices[i], expected[i], residuals[i], "PRICE DROP ↓"
        )


#SUMMARY

print("\nSummary:")
print("-" * 35)
print(f"Total observations  : {len(prices)}")
print(f"Price hikes detected: {hike_count}")
print(f"Price drops detected: {drop_count}")
print(f"Upper threshold     : {upper_threshold:.3f}")
print(f"Lower threshold     : {lower_threshold:.3f}")


#FUTURE PRICE FORECAST

steps_ahead = 5
future = []

history = prices.copy()

for _ in range(steps_ahead):
    model.fit(history)
    yhat = model.forecast(history)
    future.append(yhat)
    history = np.append(history, yhat)

print("\nFuture Price Forecasts:")
print("-" * 30)
for i, val in enumerate(future, 1):
    print(f"Day +{i:<2} → {val:7.2f}")


#SAVING ANOMALIES TO CSV

with open("detected_anomalies.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Date", "Actual", "Expected", "Residual", "Type"])

    for i in range(3, len(prices)):
        if spike_up[i]:
            writer.writerow([dates[i], prices[i], expected[i], residuals[i], "HIKE"])
        elif spike_down[i]:
            writer.writerow([dates[i], prices[i], expected[i], residuals[i], "DROP"])

print("\nAnomaly report saved as 'detected_anomalies.csv'")


#VISUALIZATION

plt.figure(figsize=(12, 6))

plt.plot(prices, label="Actual Prices", color="blue", linewidth=2)
plt.plot(expected, label="Predicted Prices", color="orange")

future_x = range(len(prices) - 1, len(prices) + len(future))
plt.plot(
    future_x,
    [prices[-1]] + future,
    label="Future Forecast",
    color="green"
)

plt.scatter(
    np.where(spike_up),
    prices[spike_up],
    color="red",
    label="Price Hike",
    zorder=5
)

plt.scatter(
    np.where(spike_down),
    prices[spike_down],
    color="purple",
    label="Price Drop",
    zorder=5
)

plt.title("ARIMA Price Forecasting with Sudden Hike & Drop Detection")
plt.xlabel("Time Index")
plt.ylabel("Price")
plt.legend()
plt.grid(True)

plt.savefig("price_chart.png")
plt.show()

print("\nChart saved as 'price_chart.png'")
