from __future__ import annotations

import argparse
import calendar
import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import mean


DATA_FILE = Path(__file__).with_name("Nat_Gas (1).csv")


def parse_date(value: str) -> date:
    """Parse common date formats used by the task and the supplied CSV."""
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%y", "%m/%d/%Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    raise ValueError(
        f"Could not parse {value!r}. Try a format like YYYY-MM-DD, e.g. 2025-03-15."
    )


def to_ordinal(day: date) -> int:
    return day.toordinal()


def month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


@dataclass(frozen=True)
class NaturalGasPriceEstimator:
    dates: list[date]
    prices: list[float]
    slope_per_day: float
    intercept: float
    monthly_seasonality: dict[int, float]

    @classmethod
    def from_csv(cls, csv_path: str | Path = DATA_FILE) -> "NaturalGasPriceEstimator":
        rows: list[tuple[date, float]] = []
        with Path(csv_path).open(newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append((parse_date(row["Dates"]), float(row["Prices"])))

        rows.sort(key=lambda item: item[0])
        dates = [item[0] for item in rows]
        prices = [item[1] for item in rows]
        slope, intercept = cls._linear_regression(dates, prices)
        seasonality = cls._monthly_seasonality(dates, prices, slope, intercept)
        return cls(dates, prices, slope, intercept, seasonality)

    @staticmethod
    def _linear_regression(dates: list[date], prices: list[float]) -> tuple[float, float]:
        xs = [to_ordinal(day) for day in dates]
        x_bar = mean(xs)
        y_bar = mean(prices)
        variance = sum((x - x_bar) ** 2 for x in xs)
        covariance = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, prices))
        slope = covariance / variance
        intercept = y_bar - slope * x_bar
        return slope, intercept

    @staticmethod
    def _monthly_seasonality(
        dates: list[date], prices: list[float], slope: float, intercept: float
    ) -> dict[int, float]:
        residuals_by_month: dict[int, list[float]] = {month: [] for month in range(1, 13)}
        for day, price in zip(dates, prices):
            trend_price = slope * to_ordinal(day) + intercept
            residuals_by_month[day.month].append(price - trend_price)
        return {
            month: mean(residuals) if residuals else 0.0
            for month, residuals in residuals_by_month.items()
        }

    @property
    def first_date(self) -> date:
        return self.dates[0]

    @property
    def last_date(self) -> date:
        return self.dates[-1]

    @property
    def extrapolation_end(self) -> date:
        return month_end(self.last_date.year + 1, self.last_date.month)

    def estimate(self, requested_date: str | date) -> float:
        """Return an estimated gas purchase price for any date in the supported range.

        Historical dates are linearly interpolated between the two nearest month-end
        observations. Dates after the final observation use a trend-plus-seasonality
        extrapolation for up to one year.
        """
        day = parse_date(requested_date) if isinstance(requested_date, str) else requested_date

        if day < self.first_date:
            raise ValueError(f"Date is before the first available price: {self.first_date}")
        if day > self.extrapolation_end:
            raise ValueError(f"Date is beyond the one-year extrapolation limit: {self.extrapolation_end}")

        if day <= self.last_date:
            return self._interpolate(day)
        return self._extrapolate(day)

    def _interpolate(self, day: date) -> float:
        if day in self.dates:
            return self.prices[self.dates.index(day)]

        target = to_ordinal(day)
        for index in range(1, len(self.dates)):
            left_date = self.dates[index - 1]
            right_date = self.dates[index]
            if left_date <= day <= right_date:
                left = to_ordinal(left_date)
                right = to_ordinal(right_date)
                weight = (target - left) / (right - left)
                return self.prices[index - 1] + weight * (self.prices[index] - self.prices[index - 1])

        raise ValueError("Date was not inside the historical data range.")

    def _extrapolate(self, day: date) -> float:
        trend_price = self.slope_per_day * to_ordinal(day) + self.intercept
        return trend_price + self.monthly_seasonality[day.month]

    def plot(self, output_path: str | Path | None = None) -> None:
        """Visualize historical prices and the one-year extrapolation if matplotlib is installed."""
        try:
            if output_path:
                import matplotlib

                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("Install matplotlib to use plotting: python -m pip install matplotlib") from exc

        future_dates = []
        for offset in range(1, 13):
            month_index = self.last_date.month + offset - 1
            year = self.last_date.year + month_index // 12
            month = month_index % 12 + 1
            future_dates.append(month_end(year, month))
        future_prices = [self.estimate(day) for day in future_dates]

        plt.figure(figsize=(10, 5))
        plt.plot(self.dates, self.prices, marker="o", label="Observed month-end prices")
        plt.plot(future_dates, future_prices, marker="o", linestyle="--", label="One-year extrapolation")
        plt.title("Natural Gas Price History and Extrapolation")
        plt.xlabel("Date")
        plt.ylabel("Purchase price")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path)
        else:
            plt.show()


def estimate_price(input_date: str | date) -> float:
    """Convenience function expected by the submission prompt."""
    return NaturalGasPriceEstimator.from_csv().estimate(input_date)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate natural gas purchase prices by date.")
    parser.add_argument("date", nargs="?", help="Date to estimate, e.g. 2024-12-31")
    parser.add_argument("--plot", action="store_true", help="Show historical and extrapolated prices")
    parser.add_argument("--save-plot", help="Save the visualization to a file, e.g. gas_prices.png")
    args = parser.parse_args()

    estimator = NaturalGasPriceEstimator.from_csv()
    if args.save_plot:
        estimator.plot(args.save_plot)
    elif args.plot:
        estimator.plot()
    if args.date:
        price = estimator.estimate(args.date)
        print(f"{price:.4f}")


if __name__ == "__main__":
    main()
