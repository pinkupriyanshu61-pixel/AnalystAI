from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier


def run_model(df, algorithm):

    df = df.select_dtypes(include='number').dropna()

    if df.shape[1] < 2:
        return {"error": "Not enough numeric columns"}

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    try:
        if algorithm == "linear":
            model = LinearRegression()

        elif algorithm == "rf":
            model = RandomForestRegressor()

        elif algorithm == "dt":
            model = DecisionTreeRegressor()

        elif algorithm == "logistic":
            model = LogisticRegression(max_iter=1000)

        elif algorithm == "knn":
            model = KNeighborsClassifier()

        else:
            return {"error": "Invalid algorithm"}

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        # Decide metric
        if algorithm in ["logistic", "knn"]:
            score = accuracy_score(y_test, preds)
            metric = "Accuracy"
        else:
            score = r2_score(y_test, preds)
            metric = "R2 Score"

        return {
            "model": model.__class__.__name__,
            "score": round(score, 3),
            "metric": metric
        }

    except Exception as e:
        return {"error": str(e)}