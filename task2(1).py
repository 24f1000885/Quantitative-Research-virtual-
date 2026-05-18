from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

from app import NaturalGasPriceEstimator, parse_date


@dataclass(frozen=True)
class StorageCashFlow:
    date: date
    action: str
    volume: float
    price: float
    cash_flow: float
    inventory_after: float


def _as_dates(values: Iterable[str | date]) -> list[date]:
    return [parse_date(value) if isinstance(value, str) else value for value in values]


def _as_float_list(values: Iterable[float] | None, count: int, default: float) -> list[float]:
    if values is None:
        return [default] * count
    result = [float(value) for value in values]
    if len(result) != count:
        raise ValueError(f"Expected {count} values, received {len(result)}.")
    return result


def price_storage_contract(
    injection_dates: Iterable[str | date],
    withdrawal_dates: Iterable[str | date],
    injection_rate: float,
    withdrawal_rate: float,
    max_storage_volume: float,
    storage_cost_per_unit_per_day: float,
    injection_prices: Iterable[float] | None = None,
    withdrawal_prices: Iterable[float] | None = None,
    injection_volumes: Iterable[float] | None = None,
    withdrawal_volumes: Iterable[float] | None = None,
    initial_inventory: float = 0.0,
    estimator: NaturalGasPriceEstimator | None = None,
    return_cashflows: bool = False,
) -> float | tuple[float, list[StorageCashFlow]]:
    """Price a natural gas storage contract from its physical cash flows.

    The contract value is:

        sales proceeds from withdrawals
        minus purchase costs from injections
        minus daily storage costs on inventory held between event dates.

    Volumes are constrained by injection/withdrawal rates and storage capacity.
    If explicit volumes are omitted, the function assumes the client injects or
    withdraws the maximum possible amount on each selected date.
    """
    if injection_rate < 0 or withdrawal_rate < 0:
        raise ValueError("Injection and withdrawal rates must be non-negative.")
    if max_storage_volume < 0:
        raise ValueError("Maximum storage volume must be non-negative.")
    if storage_cost_per_unit_per_day < 0:
        raise ValueError("Storage cost must be non-negative.")
    if not 0 <= initial_inventory <= max_storage_volume:
        raise ValueError("Initial inventory must be between zero and maximum storage volume.")

    estimator = estimator or NaturalGasPriceEstimator.from_csv()
    parsed_injection_dates = _as_dates(injection_dates)
    parsed_withdrawal_dates = _as_dates(withdrawal_dates)

    injection_prices_list = _as_float_list(
        injection_prices,
        len(parsed_injection_dates),
        default=0.0,
    )
    withdrawal_prices_list = _as_float_list(
        withdrawal_prices,
        len(parsed_withdrawal_dates),
        default=0.0,
    )

    if injection_prices is None:
        injection_prices_list = [estimator.estimate(day) for day in parsed_injection_dates]
    if withdrawal_prices is None:
        withdrawal_prices_list = [estimator.estimate(day) for day in parsed_withdrawal_dates]

    injection_volumes_list = _as_float_list(
        injection_volumes,
        len(parsed_injection_dates),
        default=injection_rate,
    )
    withdrawal_volumes_list = _as_float_list(
        withdrawal_volumes,
        len(parsed_withdrawal_dates),
        default=withdrawal_rate,
    )

    events = []
    for day, price, volume in zip(parsed_injection_dates, injection_prices_list, injection_volumes_list):
        events.append((day, 0, "inject", float(volume), float(price)))
    for day, price, volume in zip(parsed_withdrawal_dates, withdrawal_prices_list, withdrawal_volumes_list):
        events.append((day, 1, "withdraw", float(volume), float(price)))
    events.sort(key=lambda item: (item[0], item[1]))

    inventory = float(initial_inventory)
    value = 0.0
    previous_date = events[0][0] if events else None
    cashflows: list[StorageCashFlow] = []

    for event_date, _, action, requested_volume, price in events:
        if requested_volume < 0:
            raise ValueError("Injection and withdrawal volumes must be non-negative.")

        if previous_date is not None:
            days_held = (event_date - previous_date).days
            if days_held < 0:
                raise ValueError("Events must not move backward in time.")
            value -= inventory * storage_cost_per_unit_per_day * days_held
        previous_date = event_date

        if action == "inject":
            if requested_volume > injection_rate:
                raise ValueError(f"Injection volume {requested_volume} exceeds rate {injection_rate}.")
            if inventory + requested_volume > max_storage_volume:
                raise ValueError("Injection schedule exceeds maximum storage volume.")
            inventory += requested_volume
            cash_flow = -requested_volume * price
        else:
            if requested_volume > withdrawal_rate:
                raise ValueError(f"Withdrawal volume {requested_volume} exceeds rate {withdrawal_rate}.")
            if requested_volume > inventory:
                raise ValueError("Withdrawal schedule exceeds available inventory.")
            inventory -= requested_volume
            cash_flow = requested_volume * price

        value += cash_flow
        cashflows.append(
            StorageCashFlow(
                date=event_date,
                action=action,
                volume=requested_volume,
                price=price,
                cash_flow=cash_flow,
                inventory_after=inventory,
            )
        )

    if return_cashflows:
        return value, cashflows
    return value


if __name__ == "__main__":
    estimator = NaturalGasPriceEstimator.from_csv()

    examples = [
        {
            "name": "Winter sale after summer injection",
            "kwargs": {
                "injection_dates": ["2024-06-30", "2024-07-31"],
                "withdrawal_dates": ["2024-12-31", "2025-01-31"],
                "injection_rate": 500_000,
                "withdrawal_rate": 500_000,
                "max_storage_volume": 1_000_000,
                "storage_cost_per_unit_per_day": 0.0005,
                "estimator": estimator,
            },
        },
        {
            "name": "Smaller custom schedule",
            "kwargs": {
                "injection_dates": ["2023-04-30", "2023-05-31", "2023-06-30"],
                "withdrawal_dates": ["2023-11-30", "2023-12-31"],
                "injection_rate": 300_000,
                "withdrawal_rate": 500_000,
                "max_storage_volume": 800_000,
                "storage_cost_per_unit_per_day": 0.0004,
                "injection_volumes": [250_000, 250_000, 200_000],
                "withdrawal_volumes": [350_000, 350_000],
                "estimator": estimator,
            },
        },
        {
            "name": "Explicit negotiated prices",
            "kwargs": {
                "injection_dates": ["2022-06-30"],
                "withdrawal_dates": ["2022-12-31"],
                "injection_prices": [10.40],
                "withdrawal_prices": [11.60],
                "injection_rate": 100_000,
                "withdrawal_rate": 100_000,
                "max_storage_volume": 100_000,
                "storage_cost_per_unit_per_day": 0.0003,
            },
        },
    ]

    for example in examples:
        value, cashflows = price_storage_contract(return_cashflows=True, **example["kwargs"])
        print(f"{example['name']}: {value:,.2f}")
        for cashflow in cashflows:
            print(
                f"  {cashflow.date} {cashflow.action:8s} "
                f"volume={cashflow.volume:,.0f} price={cashflow.price:.4f} "
                f"cash_flow={cashflow.cash_flow:,.2f} inventory={cashflow.inventory_after:,.0f}"
            )

