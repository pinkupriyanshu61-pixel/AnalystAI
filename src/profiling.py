import pandas as pd
import numpy as np
import os
import glob
import time
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor


class DataProfiler:

    def __init__(self, df):
        df = df.copy()

        # 🔥 REMOVE UNNAMED
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        # 🔥 REMOVE CONSTANT COLUMNS
        nunique = df.nunique()
        df = df.loc[:, nunique > 1]

        self.df = df

    # -----------------------------
    # BASIC INFO
    # -----------------------------
    def basic_info(self):
        return {
            "rows": self.df.shape[0],
            "cols": self.df.shape[1],
            "columns": list(self.df.columns)
        }

    # -----------------------------
    # QUALITY SCORE
    # -----------------------------
    def quality_score(self):
        missing = self.df.isna().sum().sum()
        duplicates = self.df.duplicated().sum()
        total = self.df.shape[0] * self.df.shape[1]

        score = 100 - ((missing / total) * 60 + (duplicates / len(self.df)) * 40)
        return round(score, 2)

    # -----------------------------
    # FEATURE IMPORTANCE
    # -----------------------------
    def feature_importance(self):

        df = self.df.dropna()

        numeric_df = df.select_dtypes(include='number')
        numeric_df = numeric_df.dropna(axis=1, how='all')

        if numeric_df.shape[1] < 2:
            return None

        try:
            target_col = numeric_df.var().idxmax()

            X = numeric_df.drop(columns=[target_col])
            y = numeric_df[target_col]

            X = X.iloc[:, :8]

            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)

            importance = pd.Series(model.feature_importances_, index=X.columns)

            return importance.sort_values(ascending=False)

        except Exception as e:
            print("Feature importance error:", e)
            return None

    # -----------------------------
    # INSIGHTS
    # -----------------------------
    def generate_insights(self):

        insights = []
        df = self.df

        if df.empty:
            return ["Dataset is empty"]

        numeric_cols = df.select_dtypes(include='number').columns
        categorical_cols = df.select_dtypes(include='object').columns

        if len(numeric_cols) > 0:
            max_col = df[numeric_cols].max().idxmax()
            min_col = df[numeric_cols].min().idxmin()

            insights.append(f"Highest values in '{max_col}'")
            insights.append(f"Lowest values in '{min_col}'")

        for col in categorical_cols[:2]:
            try:
                top_val = df[col].mode()[0]
                insights.append(f"Most frequent in '{col}': {top_val}")
            except:
                pass

        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr().abs()

            mask = ~np.eye(corr.shape[0], dtype=bool)
            corr_values = corr.where(mask).unstack().dropna().sort_values(ascending=False)

            if not corr_values.empty:
                pair = corr_values.index[0]
                insights.append(f"Strong relation: {pair[0]} ↔ {pair[1]}")

        importance = self.feature_importance()
        if importance is not None:
            insights.append(f"Top feature: {importance.index[0]}")

        return insights

    # -----------------------------
    # MISSING INSIGHTS
    # -----------------------------
    def missing_insights(self):

        insights = []
        missing = self.df.isna().sum()

        for col, val in missing.items():
            if val > 0:
                insights.append(f"{col}: {val} missing")

        return insights

    # -----------------------------
    # CHARTS (🔥 FULLY FIXED)
    # -----------------------------
    def generate_charts(self):

        # 🔥 DELETE OLD CHARTS
        files = glob.glob("static/reports/*.png")
        for f in files:
            try:
                os.remove(f)
            except:
                pass

        os.makedirs("static/reports", exist_ok=True)

        # 🔥 UNIQUE TIMESTAMP
        timestamp = str(int(time.time()))

        # -----------------------------
        # MISSING CHART
        # -----------------------------
        plt.figure(figsize=(6, 3))
        missing = self.df.isna().sum()

        if missing.sum() > 0:
            missing.plot(kind='bar')
            plt.title("Missing Values")
        else:
            plt.text(0.5, 0.5, "No Missing Data", ha='center')

        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(f"static/reports/missing_{timestamp}.png")
        plt.close()

        # -----------------------------
        # CORRELATION
        # -----------------------------
        numeric_df = self.df.select_dtypes(include='number')
        numeric_df = numeric_df.dropna(axis=1, how='all')

        plt.figure(figsize=(5, 4))

        if numeric_df.shape[1] >= 2:
            corr = numeric_df.corr()
            sns.heatmap(corr, cmap="coolwarm")
            plt.title("Correlation")
        else:
            plt.text(0.5, 0.5, "Not enough numeric data", ha='center')

        plt.tight_layout()
        plt.savefig(f"static/reports/corr_{timestamp}.png")
        plt.close()

        # -----------------------------
        # CATEGORY (🔥 FIXED UNIVERSAL)
        # -----------------------------
        cat_cols = self.df.select_dtypes(include="object").columns

        if len(cat_cols) > 0:
            col = cat_cols[0]

            top_categories = (
                self.df[col]
                .astype(str)
                .str.strip()
                .value_counts()
                .head(5)
            )

            plt.figure(figsize=(6, 3))
            top_categories.plot(kind='bar')

            plt.title(f"Top {col}")
            plt.xticks(rotation=30)

            plt.tight_layout()
            plt.savefig(f"static/reports/category_{timestamp}.png")
            plt.close()

        # -----------------------------
        # FEATURE IMPORTANCE
        # -----------------------------
        importance = self.feature_importance()

        if importance is not None:
            plt.figure(figsize=(5, 3))
            importance.head(5).plot(kind='bar')

            plt.title("Feature Importance")
            plt.xticks(rotation=30)

            plt.tight_layout()
            plt.savefig(f"static/reports/feature_importance_{timestamp}.png")
            plt.close()

        return timestamp  # 🔥 IMPORTANT