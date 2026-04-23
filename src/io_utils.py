import pandas as pd
import numpy as np
import os


def read_file(path: str) -> pd.DataFrame:
    """
    Reads dataset and performs UNIVERSAL CLEANING.
    Works for ANY dataset (no bias).
    """

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    try:
        # -------------------------
        # READ FILE
        # -------------------------
        if ext == ".csv":
            df = pd.read_csv(path, encoding="utf-8")

        elif ext in [".xlsx", ".xls"]:
            df = pd.read_excel(path)

        elif ext == ".json":
            df = pd.read_json(path)

        else:
            raise ValueError(f"Unsupported file format: {ext}")

        # -------------------------
        # 🔥 REMOVE UNNAMED COLUMNS (CRITICAL FIX)
        # -------------------------
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        # -------------------------
        # 🔥 CLEAN COLUMN NAMES
        # -------------------------
        df.columns = df.columns.astype(str)
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace(" ", "_")

        # -------------------------
        # CLEAN EMPTY STRINGS
        # -------------------------
        df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

        # -------------------------
        # CLEAN VALUES (NO DATASET BIAS)
        # -------------------------
        for col in df.columns:

            # Convert to string safely
            df[col] = df[col].astype(str).str.strip()

            # Normalize text (remove noise)
            df[col] = df[col].str.lower()

            # Replace invalid values
            df[col] = df[col].replace(
                [
                    "nan", "none", "null",
                    "na", "n/a",
                    "?", "-", "--", ".", ""
                ],
                np.nan
            )

        # -------------------------
        # AUTO DETECT NUMERIC
        # -------------------------
        for col in df.columns:

            converted = pd.to_numeric(df[col], errors="coerce")

            # If >50% numeric → convert
            if converted.notna().sum() > len(df) * 0.5:
                df[col] = converted

        # -------------------------
        # 🔥 SPECIAL FIX: CATEGORY NORMALIZATION
        # (handles your dataset issue)
        # -------------------------
        for col in df.select_dtypes(include="object").columns:

            df[col] = df[col].str.strip()

        # -------------------------
        # REMOVE DUPLICATES
        # -------------------------
        df.drop_duplicates(inplace=True)

        # -------------------------
        # RESET INDEX (IMPORTANT)
        # -------------------------
        df.reset_index(drop=True, inplace=True)

        return df

    except Exception as e:
        raise RuntimeError(f"Error reading file: {str(e)}")