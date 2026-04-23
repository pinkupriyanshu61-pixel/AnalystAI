from flask import Flask, render_template, request, send_file, redirect
import os
import time
import glob
import matplotlib
matplotlib.use('Agg')

import pandas as pd

from src.profiling import DataProfiler
from src.cleaning import DataCleaner
from src.io_utils import read_file
from src.modeling import run_model



app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "static/reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)


# -----------------------------
# HOME
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# DASHBOARD (SAFE ROUTE)
# -----------------------------
@app.route("/dashboard")
def dashboard():
    return "⚠️ Upload file first to see dashboard"


# -----------------------------
# ANALYZE
# -----------------------------
@app.route("/analyze", methods=["POST"])
def analyze():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    file_ext = os.path.splitext(file.filename)[1].lower()

    try:
        # 🔥 DELETE OLD CHARTS
        files = glob.glob("static/reports/*.png")
        for f in files:
            try:
                os.remove(f)
            except:
                pass

        # -----------------------------
        # LOAD DATA
        # -----------------------------
        df = read_file(filepath)

        before_missing = int(df.isna().sum().sum())

        # -----------------------------
        # COLUMN SUMMARY
        # -----------------------------
        column_summary = []

        for col in df.columns:
            column_summary.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isna().sum()),
                "unique": int(df[col].nunique()),
                "sample": str(df[col].dropna().astype(str).head(1).values[0]) if df[col].dropna().shape[0] > 0 else "N/A"
            })

        # -----------------------------
        # TYPE DISTRIBUTION
        # -----------------------------
        numeric_cols = df.select_dtypes(include=['number']).columns
        categorical_cols = df.select_dtypes(include=['object', 'string']).columns

        dtype_distribution = {
            "numeric": len(numeric_cols),
            "categorical": len(categorical_cols)
        }

        # -----------------------------
        # PROFILING
        # -----------------------------
        profiler = DataProfiler(df)

        basic = profiler.basic_info()
        insights = profiler.generate_insights()
        missing_info = profiler.missing_insights()
        score = profiler.quality_score()

        importance = profiler.feature_importance()
        timestamp = profiler.generate_charts()

        # -----------------------------
        # CLEANING
        # -----------------------------
        cleaner = DataCleaner(df)

        df = cleaner.knn_impute()
        df, _ = cleaner.drop_columns_with_missing()
        df, _ = cleaner.remove_duplicates()
        df = cleaner.treat_outliers()

        try:
            df = cleaner.feature_engineering()
        except:
            pass

        cleaned_df = df.copy()
        after_missing = int(cleaned_df.isna().sum().sum())

        # -----------------------------
        # SAVE CLEANED FILE
        # -----------------------------
        unique_id = str(int(time.time()))
        cleaned_base = os.path.join(UPLOAD_FOLDER, f"cleaned_{unique_id}")

        if file_ext == ".csv":
            cleaned_file = cleaned_base + ".csv"
            cleaned_df.to_csv(cleaned_file, index=False)

        elif file_ext in [".xlsx", ".xls"]:
            cleaned_file = cleaned_base + ".xlsx"
            cleaned_df.to_excel(cleaned_file, index=False)

        elif file_ext == ".json":
            cleaned_file = cleaned_base + ".json"
            cleaned_df.to_json(cleaned_file, orient="records")

        else:
            cleaned_file = cleaned_base + ".csv"
            cleaned_df.to_csv(cleaned_file, index=False)

        # -----------------------------
        # POST ANALYSIS
        # -----------------------------
        outliers = cleaner.detect_outliers()

        column_names = [col["name"] for col in column_summary]
        missing_values = [col["missing"] for col in column_summary]

        # -----------------------------
        # RENDER DASHBOARD
        # -----------------------------
        return render_template(
            "dashboard.html",

            rows=basic["rows"],
            cols=basic["cols"],
            score=score,

            insights=insights,
            missing_info=missing_info,

            importance=importance.to_dict() if importance is not None else None,
            outliers_count=len(outliers) if outliers is not None else 0,

            missing_chart=f"/static/reports/missing_{timestamp}.png",
            corr_chart=f"/static/reports/corr_{timestamp}.png",
            category_chart=f"/static/reports/category_{timestamp}.png",
            feature_chart=f"/static/reports/feature_importance_{timestamp}.png",

            before_missing=before_missing,
            after_missing=after_missing,

            column_summary=column_summary,
            dtype_distribution=dtype_distribution,

            column_names=column_names,
            missing_values=missing_values,

            download_file=cleaned_file
        )

    except Exception as e:
        return f"Error: {str(e)}"


# -----------------------------
# MODEL
# -----------------------------

@app.route("/model", methods=["POST"])
def model():
    algorithm = request.form.get("algorithm")

    files = os.listdir(UPLOAD_FOLDER)
    cleaned_files = [f for f in files if f.startswith("cleaned_")]

    if not cleaned_files:
        return "No cleaned file available for modeling"

    latest_file = sorted(cleaned_files)[-1]
    file_path = os.path.join(UPLOAD_FOLDER, latest_file)

    df = read_file(file_path)

    result = run_model(df, algorithm)

    if "error" in result:
        return f"Modeling Error: {result['error']}"

    return render_template("model_result.html", result=result)

# -----------------------------
# DOWNLOAD
# -----------------------------
@app.route("/download")
def download():
    files = os.listdir(UPLOAD_FOLDER)

    cleaned_files = [f for f in files if f.startswith("cleaned_")]

    if not cleaned_files:
        return "No cleaned file available"

    latest_file = sorted(cleaned_files)[-1]
    file_path = os.path.join(UPLOAD_FOLDER, latest_file)

    return send_file(file_path, as_attachment=True)


# -----------------------------
# EXTRA ROUTES (FIX 404)
# -----------------------------
@app.route("/about")
def about():
    return render_template("about.html")


@app.route('/feature')
def feature():
    return render_template('feature.html') 


@app.route("/resources")
def resources():
    return render_template("resources.html")


@app.route("/help")
def help_page():
    return render_template("help.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/pricing")
def pricing():
    return render_template("pricing.html")


# -----------------------------
# RUN
# -----------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)