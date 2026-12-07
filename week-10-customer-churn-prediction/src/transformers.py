
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cap numerical values using training-set IQR boundaries."""

    def __init__(self, columns=None, factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):

        if self.factor < 0:
            raise ValueError("Factor must be non-negative.")

        self.columns_ = (
            list(self.columns)
            if self.columns is not None
            else list(
                X.select_dtypes(include="number").columns
            )
        )

        q1 = X[self.columns_].quantile(0.25)
        q3 = X[self.columns_].quantile(0.75)

        iqr = q3 - q1

        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            ["lower_bounds_", "upper_bounds_"]
        )

        transformed = X.copy()

        for col in self.columns_:

            transformed[col] = transformed[col].clip(
                lower=self.lower_bounds_[col],
                upper=self.upper_bounds_[col]
            )

        return transformed

import numpy as np
import pandas as pd


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Generate customer-related features without target leakage."""

    FEATURE_NAMES = (
        "CLV_Proxy_12M",
        "PaymentEfficiency_Proxy",
        "AverageMonthlySpend",
        "MonthlyChargeDeviation",
        "TenureGroup",
        "ContractCommitmentMonths",
        "TenureContractRatio"
    )

    def __init__(self, features=None):
        self.features = features

    def fit(self, X, y=None):

        required_columns = [
            "Tenure",
            "MonthlyCharges",
            "TotalCharges",
            "Contract"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        self.features_ = (
            list(self.FEATURE_NAMES)
            if self.features is None
            else list(self.features)
        )

        invalid_features = set(self.features_) - set(
            self.FEATURE_NAMES
        )

        if invalid_features:
            raise ValueError(
                f"Invalid features: {invalid_features}"
            )

        return self

    @staticmethod
    def safe_divide(numerator, denominator):

        numerator = numerator.astype(float)
        denominator = denominator.astype(float)

        denominator = denominator.replace(0, np.nan)

        result = numerator.div(denominator)

        return result.replace(
            [np.inf, -np.inf], np.nan
        )

    def transform(self, X):

        check_is_fitted(self, "features_")

        X = X.copy()

        engineered = pd.DataFrame(index=X.index)

        # 1. Customer Lifetime Value proxy
        engineered["CLV_Proxy_12M"] = (
            X["MonthlyCharges"] * 12
        )

        # 2. Payment Efficiency proxy
        expected_charges = (
            X["Tenure"] * X["MonthlyCharges"]
        )

        engineered["PaymentEfficiency_Proxy"] = (
            self.safe_divide(
                X["TotalCharges"],
                expected_charges
            )
        )

        # 3. Historical average monthly charges
        engineered["AverageMonthlySpend"] = (
            self.safe_divide(
                X["TotalCharges"],
                X["Tenure"]
            )
        )

        # 4. Monthly charge deviation
        engineered["MonthlyChargeDeviation"] = (
            X["MonthlyCharges"] -
            engineered["AverageMonthlySpend"]
        )

        # 5. Customer lifecycle stage
        engineered["TenureGroup"] = pd.cut(
            X["Tenure"],
            bins=[-np.inf, 12, 24, 48, np.inf],
            labels=[
                "New",
                "Developing",
                "Established",
                "Long-term"
            ]
        ).astype("object")

        # 6. Nominal contract duration
        contract_mapping = {
            "Month-to-month": 1,
            "One year": 12,
            "Two year": 24
        }

        engineered["ContractCommitmentMonths"] = (
            X["Contract"].map(contract_mapping)
        )

        # 7. Tenure relative to contract duration
        engineered["TenureContractRatio"] = (
            self.safe_divide(
                X["Tenure"],
                engineered["ContractCommitmentMonths"]
            )
        )

        return pd.concat(
            [X, engineered[self.features_]],
            axis=1
        )


class CorrelationSelector(BaseEstimator, TransformerMixin):
    """Remove highly correlated transformed predictors."""

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):

        if not 0 < self.threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        X = np.asarray(X, dtype=float)

        self.n_features_in_ = X.shape[1]

        correlation = (
            pd.DataFrame(X)
            .corr()
            .abs()
            .fillna(0)
            .to_numpy()
        )

        selected = []

        for current in range(X.shape[1]):

            redundant = any(
                correlation[previous, current]
                >= self.threshold
                for previous in selected
            )

            if not redundant:
                selected.append(current)

        self.selected_indices_ = np.asarray(
            selected,
            dtype=int
        )

        self.support_ = np.zeros(
            self.n_features_in_,
            dtype=bool
        )

        self.support_[self.selected_indices_] = True

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            "selected_indices_"
        )

        X = np.asarray(X, dtype=float)

        if X.shape[1] != self.n_features_in_:

            raise ValueError(
                "Unexpected number of input features."
            )

        return X[:, self.selected_indices_]

    def get_support(self, indices=False):

        check_is_fitted(self, "support_")

        if indices:
            return self.selected_indices_.copy()

        return self.support_.copy()


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categories using training-set frequencies."""

    def __init__(self):
        pass

    def fit(self, X, y=None):

        X = pd.DataFrame(X).copy()

        self.n_features_in_ = X.shape[1]

        self.frequency_maps_ = [
            X.iloc[:, i].value_counts(
                normalize=True,
                dropna=False
            ).to_dict()
            for i in range(X.shape[1])
        ]

        return self

    def transform(self, X):

        check_is_fitted(self, "frequency_maps_")

        X = pd.DataFrame(X).copy()

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Unexpected number of input columns."
            )

        encoded = np.column_stack([
            X.iloc[:, i].map(
                self.frequency_maps_[i]
            ).fillna(0.0).to_numpy(dtype=float)

            for i in range(X.shape[1])
        ])

        return encoded

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "frequency_maps_")

        if input_features is None:
            input_features = [
                f"x{i}"
                for i in range(self.n_features_in_)
            ]

        return np.asarray([
            f"{feature}_Frequency"
            for feature in input_features
        ], dtype=object)
