import pandas as pd
import numpy as np

from sklearn.impute import KNNImputer
from sklearn.ensemble import IsolationForest


class DataCleaner:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # ---------------------------------------------------
    # 1. SUGGEST CLEANING ACTIONS
    # ---------------------------------------------------
    def suggest_actions(self):

        suggestions = []

        if self.df.empty:
            return ["Dataset is empty."]

        missing_percent = (self.df.isna().sum() / len(self.df)) * 100

        for col, percent in missing_percent.items():

            if percent == 0:
                continue

            elif percent > 50:
                suggestions.append(f"{col}: High missing → drop column")

            elif percent > 20:
                suggestions.append(f"{col}: Use ML imputation")

            else:
                suggestions.append(f"{col}: Fill with mean/median")

        dup_count = self.df.duplicated().sum()

        if dup_count > 0:
            suggestions.append(f"{dup_count} duplicate rows found")

        return suggestions

    # ---------------------------------------------------
    # 2. KNN IMPUTATION (🔥 FIXED)
    # ---------------------------------------------------
    def knn_impute(self):

        numeric_df = self.df.select_dtypes(include=np.number)

        if numeric_df.empty:
            return self.df

        try:
            imputer = KNNImputer(n_neighbors=3)
            imputed = imputer.fit_transform(numeric_df)

            # ✅ SAFE assignment (fixes your error)
            imputed_df = pd.DataFrame(
                imputed,
                index=numeric_df.index
            )

            for i, col in enumerate(numeric_df.columns):
                if i < imputed_df.shape[1]:
                    self.df[col] = imputed_df.iloc[:, i]

        except Exception as e:
            print("KNN failed, fallback to median:", e)

            # 🔥 fallback (important)
            for col in numeric_df.columns:
                self.df[col] = self.df[col].fillna(self.df[col].median())

        return self.df

    # ---------------------------------------------------
    # 3. DROP COLUMNS WITH HIGH MISSING
    # ---------------------------------------------------
    def drop_columns_with_missing(self, threshold=50):

        if self.df.empty:
            return self.df, []

        missing_percent = (self.df.isna().sum() / len(self.df)) * 100

        cols_to_drop = missing_percent[missing_percent > threshold].index

        self.df = self.df.drop(columns=cols_to_drop)

        return self.df, list(cols_to_drop)

    # ---------------------------------------------------
    # 4. REMOVE DUPLICATES
    # ---------------------------------------------------
    def remove_duplicates(self):

        if self.df.empty:
            return self.df, 0

        before = len(self.df)

        self.df = self.df.drop_duplicates()

        after = len(self.df)

        return self.df, before - after

    # ---------------------------------------------------
    # 5. OUTLIER DETECTION
    # ---------------------------------------------------
    def detect_outliers(self):

        numeric_df = self.df.select_dtypes(include=np.number)

        if numeric_df.empty:
            return pd.DataFrame()

        try:
            model = IsolationForest(contamination=0.05, random_state=42)
            preds = model.fit_predict(numeric_df)

            return self.df[preds == -1]

        except:
            return pd.DataFrame()

    # ---------------------------------------------------
    # 6. OUTLIER TREATMENT
    # ---------------------------------------------------
    def treat_outliers(self, columns=None):

        if self.df.empty:
            return self.df

        df = self.df

        if columns is None:
            columns = df.select_dtypes(include=np.number).columns

        for col in columns:

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            df[col] = df[col].clip(lower, upper)

        self.df = df
        return self.df

    # ---------------------------------------------------
    # 7. FEATURE ENGINEERING (🔥 UNIVERSAL + SAFE)
    # ---------------------------------------------------
    def feature_engineering(self):

        df = self.df.copy()

        numeric_cols = df.select_dtypes(include=np.number).columns
        categorical_cols = df.select_dtypes(include='object').columns

        # ✅ LIMIT to avoid explosion
        numeric_cols = numeric_cols[:5]
        categorical_cols = categorical_cols[:3]

        # Ratio Features
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col1 = numeric_cols[i]
                col2 = numeric_cols[j]

                df[f"{col1}_to_{col2}"] = df[col1] / (df[col2] + 1)

        # Polynomial
        for col in numeric_cols:
            df[f"{col}_squared"] = df[col] ** 2

        # Log
        for col in numeric_cols:
            df[f"{col}_log"] = np.log1p(df[col])

        # Binning
        for col in numeric_cols:
            try:
                df[f"{col}_bin"] = pd.qcut(
                    df[col], q=4, labels=False, duplicates='drop'
                )
            except:
                pass

        # Frequency Encoding
        for col in categorical_cols:
            freq = df[col].value_counts()
            df[f"{col}_freq"] = df[col].map(freq)

        self.df = df
        return self.df

    # ---------------------------------------------------
    # 8. GET DATA
    # ---------------------------------------------------
    def get_cleaned_data(self):
        return self.df