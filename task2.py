import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


cwd = os.getcwd()

print("Current working directory: {0}".format(cwd))
print("os.getcwd() returns an object of type {0}".format(type(cwd)))

# The CSV is already in the current working directory.
# os.chdir("Nat_Gas (1).csv") would fail because that is a file, not a folder.

# Let's jump into task 1 again so task 2 can use the price estimate.

df = pd.read_csv("Nat_Gas(1).csv")
df["Dates"] = pd.to_datetime(df["Dates"], format="%m/%d/%y")
prices = df["Prices"].values
dates = df["Dates"].values

# Plot prices against dates.
fig, ax = plt.subplots()
ax.plot(dates, prices, "-")
ax.set_xlabel("Date")
ax.set_ylabel("Price")
ax.set_title("Natural Gas Prices")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig("task2_price_history.png")
plt.close()

# From the plot we can see the prices have a natural frequency of around a year,
# but trend upwards. We can do a linear regression to get the trend, and then fit
# a sin function to the variation in each year.

start_date = date(2020, 10, 31)
end_date = date(2024, 9, 30)
months = []
year = start_date.year
month = start_date.month + 1

while True:
    current = date(year, month, 1) + timedelta(days=-1)
    months.append(current)
    if current.month == end_date.month and current.year == end_date.year:
        break
    month = ((month + 1) % 12) or 12
    if month == 1:
        year += 1

days_from_start = [(day - start_date).days for day in months]


def simple_regression(x, y):
    xbar = np.mean(x)
    ybar = np.mean(y)
    slope = np.sum((x - xbar) * (y - ybar)) / np.sum((x - xbar) ** 2)
    intercept = ybar - slope * xbar
    return slope, intercept


time = np.array(days_from_start)
slope, intercept = simple_regression(time, prices)

# Plot linear trend.
plt.plot(time, prices)
plt.plot(time, time * slope + intercept)
plt.xlabel("Days from start date")
plt.ylabel("Price")
plt.title("Linear Trend of Monthly Input Prices")
plt.savefig("task2_linear_trend.png")
plt.close()
print(slope, intercept)

# Fit the intra-year variation using a sine/cosine model.
sin_prices = prices - (time * slope + intercept)
sin_time = np.sin(time * 2 * np.pi / 365)
cos_time = np.cos(time * 2 * np.pi / 365)


def bilinear_regression(y, x1, x2):
    slope1 = np.sum(y * x1) / np.sum(x1**2)
    slope2 = np.sum(y * x2) / np.sum(x2**2)
    return slope1, slope2


slope1, slope2 = bilinear_regression(sin_prices, sin_time, cos_time)

amplitude = np.sqrt(slope1**2 + slope2**2)
shift = np.arctan2(slope2, slope1)

plt.plot(time, amplitude * np.sin(time * 2 * np.pi / 365 + shift))
plt.plot(time, sin_prices)
plt.title("Smoothed Estimate of Monthly Input Prices")
plt.savefig("task2_smoothed_variation.png")
plt.close()


def interpolate(input_date):
    input_date = pd.Timestamp(input_date).date()
    days = (input_date - start_date).days

    if days in days_from_start:
        return prices[days_from_start.index(days)]

    return amplitude * np.sin(days * 2 * np.pi / 365 + shift) + days * slope + intercept


# Create a range of continuous dates from start date to one year beyond the data.
extrapolated_end_date = date(2025, 9, 30)
continuous_dates = pd.date_range(
    start=pd.Timestamp(start_date),
    end=pd.Timestamp(extrapolated_end_date),
    freq="D",
)

# Plot the smoothed estimate of the full dataset using interpolation/extrapolation.
plt.plot(continuous_dates, [interpolate(day) for day in continuous_dates], label="Smoothed Estimate")
plt.plot(dates, prices, "o", label="Monthly Input Prices")
plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Natural Gas Prices")
plt.legend()
plt.savefig("task2_price_fit.png")
plt.close()

print(f"Amplitude: {amplitude:.4f}")
print(f"Shift: {shift:.4f}")
print(f"Slope: {slope:.4f}")
print(f"Intercept: {intercept:.4f}")


# Now let's jump into task 2.

def price_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    withdrawal_rate,
    max_storage_volume,
    storage_cost,
    injection_prices=None,
    withdrawal_prices=None,
    injection_volumes=None,
    withdrawal_volumes=None,
):
    """
    Price a gas storage contract.

    Contract value =
    money received from selling gas on withdrawal dates
    - money paid to buy gas on injection dates
    - storage costs while gas is held.

    Assumptions:
    - no transport delay
    - zero interest rates
    - no weekend, market holiday, or bank holiday adjustments
    """
    injection_dates = [pd.Timestamp(day).date() for day in injection_dates]
    withdrawal_dates = [pd.Timestamp(day).date() for day in withdrawal_dates]

    if injection_prices is None:
        injection_prices = [interpolate(day) for day in injection_dates]
    if withdrawal_prices is None:
        withdrawal_prices = [interpolate(day) for day in withdrawal_dates]

    if injection_volumes is None:
        injection_volumes = [injection_rate] * len(injection_dates)
    if withdrawal_volumes is None:
        withdrawal_volumes = [withdrawal_rate] * len(withdrawal_dates)

    if len(injection_prices) != len(injection_dates):
        raise ValueError("There must be one injection price for each injection date.")
    if len(withdrawal_prices) != len(withdrawal_dates):
        raise ValueError("There must be one withdrawal price for each withdrawal date.")
    if len(injection_volumes) != len(injection_dates):
        raise ValueError("There must be one injection volume for each injection date.")
    if len(withdrawal_volumes) != len(withdrawal_dates):
        raise ValueError("There must be one withdrawal volume for each withdrawal date.")

    events = []

    for i in range(len(injection_dates)):
        events.append(
            {
                "date": injection_dates[i],
                "type": "injection",
                "volume": injection_volumes[i],
                "price": injection_prices[i],
            }
        )

    for i in range(len(withdrawal_dates)):
        events.append(
            {
                "date": withdrawal_dates[i],
                "type": "withdrawal",
                "volume": withdrawal_volumes[i],
                "price": withdrawal_prices[i],
            }
        )

    events = sorted(events, key=lambda item: item["date"])

    value = 0
    stored_volume = 0
    previous_date = None
    cashflows = []

    for event in events:
        event_date = event["date"]
        event_type = event["type"]
        volume = event["volume"]
        price = event["price"]

        if previous_date is not None:
            days_in_storage = (event_date - previous_date).days
            value -= stored_volume * storage_cost * days_in_storage

        if event_type == "injection":
            if volume > injection_rate:
                raise ValueError("Injection volume is greater than the injection rate.")
            if stored_volume + volume > max_storage_volume:
                raise ValueError("Storage capacity exceeded.")

            stored_volume += volume
            cashflow = -volume * price
            value += cashflow

        else:
            if volume > withdrawal_rate:
                raise ValueError("Withdrawal volume is greater than the withdrawal rate.")
            if volume > stored_volume:
                raise ValueError("Cannot withdraw more gas than is currently stored.")

            stored_volume -= volume
            cashflow = volume * price
            value += cashflow

        cashflows.append(
            {
                "date": event_date,
                "type": event_type,
                "volume": volume,
                "price": price,
                "cashflow": cashflow,
                "stored_volume_after_event": stored_volume,
            }
        )

        previous_date = event_date

    return value, cashflows


# Test the code by selecting a few sample inputs.

contract_value_1, cashflows_1 = price_contract(
    injection_dates=["2024-06-30", "2024-07-31"],
    withdrawal_dates=["2024-12-31", "2025-01-31"],
    injection_rate=500000,
    withdrawal_rate=500000,
    max_storage_volume=1000000,
    storage_cost=0.0005,
)

print("\nSample contract 1 value: {0:,.2f}".format(contract_value_1))
print(pd.DataFrame(cashflows_1))

contract_value_2, cashflows_2 = price_contract(
    injection_dates=["2023-04-30", "2023-05-31", "2023-06-30"],
    withdrawal_dates=["2023-11-30", "2023-12-31"],
    injection_rate=300000,
    withdrawal_rate=500000,
    max_storage_volume=800000,
    storage_cost=0.0004,
    injection_volumes=[250000, 250000, 200000],
    withdrawal_volumes=[350000, 350000],
)

print("\nSample contract 2 value: {0:,.2f}".format(contract_value_2))
print(pd.DataFrame(cashflows_2))

contract_value_3, cashflows_3 = price_contract(
    injection_dates=["2022-06-30"],
    withdrawal_dates=["2022-12-31"],
    injection_prices=[10.40],
    withdrawal_prices=[11.60],
    injection_rate=100000,
    withdrawal_rate=100000,
    max_storage_volume=100000,
    storage_cost=0.0003,
)

print("\nSample contract 3 value: {0:,.2f}".format(contract_value_3))
print(pd.DataFrame(cashflows_3))
