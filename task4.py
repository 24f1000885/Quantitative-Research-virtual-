from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATA_FILE = Path(__file__).with_name("Task 3 and 4_Loan_Data.csv")


@dataclass
class FicoRatingMap:
    boundaries: list[int]
    default_rates: list[float]
    counts: list[int]
    method: str

    def rating_from_fico(self, fico_score):
        """
        Map a FICO score to a rating.

        Lower rating means better credit quality:
        rating 1 is the best bucket, and rating num_buckets is the worst bucket.
        """
        bucket_index = 0
        for upper_boundary in self.boundaries:
            if fico_score <= upper_boundary:
                break
            bucket_index += 1

        if bucket_index >= len(self.boundaries):
            bucket_index = len(self.boundaries) - 1

        return len(self.boundaries) - bucket_index

    def as_table(self):
        rows = []
        lower_boundary = "-inf"

        for index, upper_boundary in enumerate(self.boundaries):
            rows.append(
                {
                    "rating": len(self.boundaries) - index,
                    "fico_min": lower_boundary,
                    "fico_max": upper_boundary,
                    "records": self.counts[index],
                    "default_rate": self.default_rates[index],
                }
            )
            lower_boundary = upper_boundary + 1

        return pd.DataFrame(rows).sort_values("rating")


def load_data():
    return pd.read_csv(DATA_FILE)


def get_fico_summary(df):
    """
    Compress the data to one row per FICO score.

    This makes the dynamic programming faster and keeps the bucket boundaries on
    actual observed FICO score values.
    """
    summary = (
        df.groupby("fico_score")["default"]
        .agg(records="count", defaults="sum")
        .reset_index()
        .sort_values("fico_score")
    )
    return summary


def segment_log_likelihood(prefix_records, prefix_defaults, start, end):
    """
    Log-likelihood contribution for FICO score groups from start to end inclusive.
    """
    records = prefix_records[end + 1] - prefix_records[start]
    defaults = prefix_defaults[end + 1] - prefix_defaults[start]
    non_defaults = records - defaults

    if records == 0:
        return -np.inf

    probability_default = defaults / records

    if probability_default == 0:
        default_part = 0
    else:
        default_part = defaults * np.log(probability_default)

    if probability_default == 1:
        non_default_part = 0
    else:
        non_default_part = non_defaults * np.log(1 - probability_default)

    return default_part + non_default_part


def segment_squared_error(prefix_records, prefix_score_sum, prefix_score_squared_sum, start, end):
    """
    Within-bucket squared error if all FICO scores in the segment are represented
    by that segment's weighted mean FICO score.
    """
    records = prefix_records[end + 1] - prefix_records[start]
    score_sum = prefix_score_sum[end + 1] - prefix_score_sum[start]
    score_squared_sum = prefix_score_squared_sum[end + 1] - prefix_score_squared_sum[start]

    if records == 0:
        return np.inf

    return score_squared_sum - (score_sum**2 / records)


def dynamic_programming_buckets(summary, num_buckets, method="log_likelihood", min_records_per_bucket=100):
    """
    Find optimal FICO bucket boundaries using dynamic programming.

    method="log_likelihood" maximizes default/non-default likelihood within each bucket.
    method="mse" minimizes within-bucket squared error of FICO scores.
    """
    if num_buckets < 1:
        raise ValueError("num_buckets must be at least 1.")

    scores = summary["fico_score"].to_numpy()
    records_by_score = summary["records"].to_numpy()
    defaults_by_score = summary["defaults"].to_numpy()
    num_scores = len(scores)

    if num_buckets > num_scores:
        raise ValueError("num_buckets cannot exceed the number of distinct FICO scores.")
    if min_records_per_bucket < 1:
        raise ValueError("min_records_per_bucket must be at least 1.")
    if min_records_per_bucket * num_buckets > records_by_score.sum():
        raise ValueError("min_records_per_bucket is too large for this number of buckets.")

    prefix_records = np.concatenate([[0], np.cumsum(records_by_score)])
    prefix_defaults = np.concatenate([[0], np.cumsum(defaults_by_score)])
    prefix_score_sum = np.concatenate([[0], np.cumsum(scores * records_by_score)])
    prefix_score_squared_sum = np.concatenate([[0], np.cumsum((scores**2) * records_by_score)])

    if method == "log_likelihood":
        objective = np.full((num_buckets + 1, num_scores), -np.inf)
        better = lambda candidate, current: candidate > current
    elif method == "mse":
        objective = np.full((num_buckets + 1, num_scores), np.inf)
        better = lambda candidate, current: candidate < current
    else:
        raise ValueError("method must be either 'log_likelihood' or 'mse'.")

    split_points = np.full((num_buckets + 1, num_scores), -1, dtype=int)

    for end in range(num_scores):
        records = prefix_records[end + 1] - prefix_records[0]
        if records < min_records_per_bucket:
            continue
        if method == "log_likelihood":
            objective[1, end] = segment_log_likelihood(prefix_records, prefix_defaults, 0, end)
        else:
            objective[1, end] = segment_squared_error(
                prefix_records,
                prefix_score_sum,
                prefix_score_squared_sum,
                0,
                end,
            )

    for bucket in range(2, num_buckets + 1):
        for end in range(bucket - 1, num_scores):
            for previous_end in range(bucket - 2, end):
                start = previous_end + 1
                records = prefix_records[end + 1] - prefix_records[start]
                if records < min_records_per_bucket:
                    continue

                if method == "log_likelihood":
                    segment_score = segment_log_likelihood(
                        prefix_records,
                        prefix_defaults,
                        start,
                        end,
                    )
                    candidate = objective[bucket - 1, previous_end] + segment_score
                else:
                    segment_score = segment_squared_error(
                        prefix_records,
                        prefix_score_sum,
                        prefix_score_squared_sum,
                        start,
                        end,
                    )
                    candidate = objective[bucket - 1, previous_end] + segment_score

                if better(candidate, objective[bucket, end]):
                    objective[bucket, end] = candidate
                    split_points[bucket, end] = previous_end

    boundaries_index = []
    end = num_scores - 1

    if not np.isfinite(objective[num_buckets, end]):
        raise ValueError("No valid bucket assignment found. Try fewer buckets or a smaller minimum bucket size.")

    for bucket in range(num_buckets, 0, -1):
        boundaries_index.append(end)
        end = split_points[bucket, end]

    boundaries_index = sorted(boundaries_index)
    boundaries = [int(scores[index]) for index in boundaries_index]

    return boundaries


def create_rating_map(num_buckets=10, method="log_likelihood", min_records_per_bucket=100):
    df = load_data()
    summary = get_fico_summary(df)
    boundaries = dynamic_programming_buckets(
        summary,
        num_buckets,
        method=method,
        min_records_per_bucket=min_records_per_bucket,
    )

    counts = []
    default_rates = []
    previous_boundary = -np.inf

    for boundary in boundaries:
        bucket = df[(df["fico_score"] > previous_boundary) & (df["fico_score"] <= boundary)]
        counts.append(int(len(bucket)))
        default_rates.append(float(bucket["default"].mean()))
        previous_boundary = boundary

    return FicoRatingMap(
        boundaries=boundaries,
        default_rates=default_rates,
        counts=counts,
        method=method,
    )


def fico_rating(fico_score, num_buckets=10, method="log_likelihood", min_records_per_bucket=100):
    rating_map = create_rating_map(
        num_buckets=num_buckets,
        method=method,
        min_records_per_bucket=min_records_per_bucket,
    )
    return rating_map.rating_from_fico(fico_score)


if __name__ == "__main__":
    number_of_buckets = 10

    likelihood_rating_map = create_rating_map(
        num_buckets=number_of_buckets,
        method="log_likelihood",
    )

    mse_rating_map = create_rating_map(
        num_buckets=number_of_buckets,
        method="mse",
    )

    print("Log-likelihood optimized FICO rating map:")
    print(likelihood_rating_map.as_table().to_string(index=False))

    print("\nMean squared error optimized FICO rating map:")
    print(mse_rating_map.as_table().to_string(index=False))

    sample_scores = [520, 580, 640, 700, 760, 820]
    print("\nSample ratings using the log-likelihood map:")
    for score in sample_scores:
        print("FICO {0}: rating {1}".format(score, likelihood_rating_map.rating_from_fico(score)))
