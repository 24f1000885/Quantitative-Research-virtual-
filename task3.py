"""Here is your task
The risk manager has collected data on the loan borrowers. The data is in tabular format, with each row providing details of the borrower, including their income, total loans outstanding, and a few other metrics. There is also a column indicating if the borrower has previously defaulted on a loan. You must use this data to build a model that, given details for any loan described above, will predict the probability that the borrower will default (also known as PD: the probability of default). Use the provided data to train a function that will estimate the probability of default for a borrower. Assuming a recovery rate of 10%, this can be used to give the expected loss on a loan.

You should produce a function that can take in the properties of a loan and output the expected loss.
You can explore any technique ranging from a simple regression or a decision tree to something more advanced. You can also use multiple methods and provide a comparative analysis."""


import pandas as pd

from dataclasses import dataclass
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATA_FILE = Path(__file__).with_name("Task 3 and 4_Loan_Data.csv")
RECOVERY_RATE = 0.10
FEATURE_COLUMNS = [
    "credit_lines_outstanding",
    "loan_amt_outstanding",
    "total_debt_outstanding",
    "income",
    "years_employed",
    "fico_score",
]
TARGET_COLUMN = "default"


@dataclass
class LoanDefaultModel:
    model: object
    feature_columns: list[str]
    metrics: pd.DataFrame

    def probability_of_default(self, loan_properties: dict) -> float:
        row = pd.DataFrame([loan_properties])
        missing_columns = [column for column in self.feature_columns if column not in row.columns]
        if missing_columns:
            raise ValueError(f"Missing required loan properties: {missing_columns}")

        probability = self.model.predict_proba(row[self.feature_columns])[0, 1]
        return float(probability)

    def expected_loss(self, loan_properties: dict, recovery_rate: float = RECOVERY_RATE) -> float:
        if not 0 <= recovery_rate <= 1:
            raise ValueError("Recovery rate must be between 0 and 1.")

        exposure = float(loan_properties["loan_amt_outstanding"])
        pd_estimate = self.probability_of_default(loan_properties)
        loss_given_default = 1 - recovery_rate
        return exposure * pd_estimate * loss_given_default


def load_loan_data(csv_path: str | Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    expected_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = expected_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")
    return df


def build_candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


def train_default_model(csv_path: str | Path = DATA_FILE) -> LoanDefaultModel:
    df = load_loan_data(csv_path)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    results = []
    trained_models = {}

    for name, model in build_candidate_models().items():
        model.fit(x_train, y_train)
        pd_predictions = model.predict_proba(x_test)[:, 1]
        class_predictions = (pd_predictions >= 0.5).astype(int)

        results.append(
            {
                "model": name,
                "roc_auc": roc_auc_score(y_test, pd_predictions),
                "brier_score": brier_score_loss(y_test, pd_predictions),
                "accuracy": accuracy_score(y_test, class_predictions),
            }
        )
        trained_models[name] = model

    metrics = pd.DataFrame(results).sort_values(
        by=["roc_auc", "brier_score"],
        ascending=[False, True],
    )
    best_model_name = metrics.iloc[0]["model"]

    return LoanDefaultModel(
        model=trained_models[best_model_name],
        feature_columns=FEATURE_COLUMNS,
        metrics=metrics,
    )


_MODEL: LoanDefaultModel | None = None


def get_model() -> LoanDefaultModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = train_default_model()
    return _MODEL


def predict_probability_of_default(
    credit_lines_outstanding: int,
    loan_amt_outstanding: float,
    total_debt_outstanding: float,
    income: float,
    years_employed: int,
    fico_score: int,
) -> float:
    loan_properties = {
        "credit_lines_outstanding": credit_lines_outstanding,
        "loan_amt_outstanding": loan_amt_outstanding,
        "total_debt_outstanding": total_debt_outstanding,
        "income": income,
        "years_employed": years_employed,
        "fico_score": fico_score,
    }
    return get_model().probability_of_default(loan_properties)


def expected_loss(
    credit_lines_outstanding: int,
    loan_amt_outstanding: float,
    total_debt_outstanding: float,
    income: float,
    years_employed: int,
    fico_score: int,
    recovery_rate: float = RECOVERY_RATE,
) -> float:
    loan_properties = {
        "credit_lines_outstanding": credit_lines_outstanding,
        "loan_amt_outstanding": loan_amt_outstanding,
        "total_debt_outstanding": total_debt_outstanding,
        "income": income,
        "years_employed": years_employed,
        "fico_score": fico_score,
    }
    return get_model().expected_loss(loan_properties, recovery_rate=recovery_rate)


if __name__ == "__main__":
    default_model = train_default_model()
    print("Model comparison on holdout data:")
    print(default_model.metrics.to_string(index=False))
    print("\nSelected model: {0}".format(default_model.metrics.iloc[0]["model"]))

    sample_loans = [
        {
            "credit_lines_outstanding": 0,
            "loan_amt_outstanding": 5221.55,
            "total_debt_outstanding": 3915.47,
            "income": 78039.39,
            "years_employed": 5,
            "fico_score": 605,
        },
        {
            "credit_lines_outstanding": 5,
            "loan_amt_outstanding": 1958.93,
            "total_debt_outstanding": 8228.75,
            "income": 26648.44,
            "years_employed": 2,
            "fico_score": 572,
        },
        {
            "credit_lines_outstanding": 2,
            "loan_amt_outstanding": 10000.00,
            "total_debt_outstanding": 15000.00,
            "income": 45000.00,
            "years_employed": 3,
            "fico_score": 640,
        },
    ]

    print("\nSample expected loss estimates:")
    for index, loan in enumerate(sample_loans, start=1):
        pd_estimate = default_model.probability_of_default(loan)
        loss = default_model.expected_loss(loan)
        print(
            "Loan {0}: PD={1:.2%}, expected loss={2:,.2f}".format(
                index,
                pd_estimate,
                loss,
            )
        )
