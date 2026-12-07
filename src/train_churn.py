
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

SNAPSHOT = pd.Timestamp("2026-03-31")

NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week",
    "sports_hours_per_week", "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL


def build_features(subscribers, recharges):
    """Build subscriber features using recharge history up to 31 March 2026."""
    sub = subscribers.copy()
    sub["subscriber_id"] = sub["subscriber_id"].astype(str)

    rec = recharges.copy()
    rec["recharge_date"] = pd.to_datetime(rec["recharge_date"])
    rec = rec[
        (rec["recharge_date"] >= SNAPSHOT - pd.DateOffset(months=6) + pd.Timedelta(days=1))
        & (rec["recharge_date"] <= SNAPSHOT)
    ].copy()

    rec["status"] = rec["status"].astype(str).str.lower()

    success = rec[rec["status"] == "success"]
    failed = rec[rec["status"] == "failed"]

    success_counts = success.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()
    last_success = success.groupby("subscriber_id")["recharge_date"].max()

    sub["n_success_6m"] = sub["subscriber_id"].map(success_counts).fillna(0)
    sub["n_failed_6m"] = sub["subscriber_id"].map(failed_counts).fillna(0)

    sub["recency_days"] = (
        SNAPSHOT - sub["subscriber_id"].map(last_success)
    ).dt.days

    return sub


def make_preprocessor():
    """Create preprocessing fitted only within the training pipeline."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])


def metrics(y_true, predictions):
    """Return classification metrics for the churn class."""
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0)
    }


def threshold_cost(y_true, probabilities, threshold):
    """Calculate business cost for a proposed churn alert threshold."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return 1200 * fn + 300 * fp


def choose_threshold(y_true, probabilities):
    """Select the lowest-cost threshold using validation data only."""
    candidates = np.round(np.arange(0.10, 0.901, 0.05), 2)
    costs = [(threshold_cost(y_true, probabilities, t), t) for t in candidates]
    return min(costs)


def main():
    """Run the complete Part B churn modelling workflow."""
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    data = build_features(subscribers, recharges)

    print("\n1. FEATURE TABLE")
    print("Rows:", len(data))
    print("Numeric features:", len(NUMERIC))
    print("Categorical features:", len(CATEGORICAL))
    print("Missing recency:", data["recency_days"].isna().sum())
    print("Class balance:")
    print(data["churned"].value_counts().sort_index())

    X = data[FEATURES].copy()
    y = data["churned"].astype(int)
    ids = data["subscriber_id"].copy()

    # Split test first; do not use it for fitting or threshold selection.
    X_trainval, X_test, y_trainval, y_test, id_trainval, id_test = (
        train_test_split(
            X, y, ids, test_size=0.20, stratify=y, random_state=42
        )
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.25, stratify=y_trainval, random_state=42
    )

    print("\n2. SPLIT SIZES")
    for name, xx, yy in [
        ("Train", X_train, y_train),
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test)
    ]:
        print(name, len(xx), "churners:", int(yy.sum()))

    # Leakage experiment: deliberately include both unavailable-at-prediction columns.
    leak_features = FEATURES + ["closure_request_logged", "next_cycle_recharge_inr"]
    leak_num = NUMERIC + ["next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL + ["closure_request_logged"]

    leak_pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), leak_num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), leak_cat)
    ])

    leak_data = data.copy()
    X_leak = leak_data[leak_features].copy()
    XL_trainval, XL_test, yl_trainval, yl_test = train_test_split(
        X_leak, y, test_size=0.20, stratify=y, random_state=42
    )
    XL_train, XL_val, yl_train, yl_val = train_test_split(
        XL_trainval, yl_trainval, test_size=0.25,
        stratify=yl_trainval, random_state=42
    )

    leak_model = Pipeline([
        ("prep", leak_pre),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    leak_model.fit(XL_train, yl_train)
    leak_pred = leak_model.predict(XL_val)

    print("\n3. LEAKAGE EXPERIMENT")
    print("With leakage:", metrics(yl_val, leak_pred))

    # Fit ordinary preprocessing on training rows only.
    preprocessor = make_preprocessor()
    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_train)
    print("\n4. PREPROCESSING")
    print("Output columns:", len(preprocessor.get_feature_names_out()))
    print("Missing values after transform:", np.isnan(
        transformed.toarray() if hasattr(transformed, "toarray") else transformed
    ).sum())
    print("Training median age:",
          preprocessor.named_transformers_["num"]
          .named_steps["imputer"].statistics_[1])
    print("Scaler mean tenure:",
          preprocessor.named_transformers_["num"]
          .named_steps["scaler"].mean_[0])
    print("Full data mean tenure:", data["tenure_months"].mean())

    # Baseline and simple models.
    print("\n5. BASELINE AND SIMPLE MODELS")
    majority = np.zeros(len(y_val), dtype=int)
    print("Majority baseline:", metrics(y_val, majority))

    lr_simple = Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    lr_simple.fit(X_train, y_train)
    print("Simple logistic regression:", metrics(y_val, lr_simple.predict(X_val)))

    tree = Pipeline([
        ("prep", make_preprocessor()),
        ("model", DecisionTreeClassifier(random_state=42))
    ])
    tree.fit(X_train, y_train)
    print("Tree train accuracy:", accuracy_score(y_train, tree.predict(X_train)))
    print("Tree validation:", metrics(y_val, tree.predict(X_val)))

    forest_default = Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    forest_default.fit(X_train, y_train)
    print("Default forest train accuracy:",
          accuracy_score(y_train, forest_default.predict(X_train)))
    print("Default forest validation:",
          metrics(y_val, forest_default.predict(X_val)))

    print("\nDecision tree depth sweep:")
    for depth in range(1, 11):
        model = Pipeline([
            ("prep", make_preprocessor()),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
        ])
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        val_f1 = f1_score(y_val, model.predict(X_val), zero_division=0)
        print(depth, round(train_acc, 3), round(val_f1, 3))

    # Grid searches on training data only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    lr_grid = GridSearchCV(
        lr_pipe,
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1", cv=cv, n_jobs=-1, return_train_score=False
    )
    lr_grid.fit(X_train, y_train)

    rf_pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(random_state=42))
    ])
    rf_grid = GridSearchCV(
        rf_pipe,
        {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5]
        },
        scoring="f1", cv=cv, n_jobs=-1, return_train_score=False
    )
    rf_grid.fit(X_train, y_train)

    print("\n6. GRID SEARCH")
    for name, grid in [("Logistic", lr_grid), ("Random forest", rf_grid)]:
        std = grid.cv_results_["std_test_score"][grid.best_index_]
        print(name, "best params:", grid.best_params_)
        print(name, "best mean CV F1:", round(grid.best_score_, 3),
              "std:", round(std, 3))
    print("RF combinations:", 45, "model fits:", 225)

    # Threshold selection uses validation probabilities only.
    lr_val_prob = lr_grid.best_estimator_.predict_proba(X_val)[:, 1]
    rf_val_prob = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]

    lr_cost, lr_threshold = choose_threshold(y_val, lr_val_prob)
    rf_cost, rf_threshold = choose_threshold(y_val, rf_val_prob)

    print("\n7. VALIDATION THRESHOLDS")
    print("Logistic:", lr_threshold, "cost:", lr_cost)
    print("Random forest:", rf_threshold, "cost:", rf_cost)

    # Test is evaluated only after both thresholds are selected.
    selected_name, selected_model, selected_threshold = (
        ("Logistic", lr_grid.best_estimator_, lr_threshold)
        if lr_cost <= rf_cost
        else ("Random forest", rf_grid.best_estimator_, rf_threshold)
    )

    print("\n8. TEST EVALUATION")
    test_results = {}
    for name, model, threshold in [
        ("Logistic", lr_grid.best_estimator_, lr_threshold),
        ("Random forest", rf_grid.best_estimator_, rf_threshold)
    ]:
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()
        cost = 1200 * fn + 300 * fp
        print(name, "TN/FP/FN/TP:", tn, fp, fn, tp)
        print(name, "metrics:", metrics(y_test, predictions))
        print(name, "cost:", cost)
        test_results[name] = (model, threshold, probabilities, cost)

    print("No action cost:", 1200 * int(y_test.sum()))
    print("Offer everybody cost:", 300 * int((y_test == 0).sum()))

    print("\nSelected by validation cost:", selected_name)
    model = selected_model
    threshold = selected_threshold

    # Feature importance and logistic regression coefficients.
    rf_best = rf_grid.best_estimator_
    names = rf_best.named_steps["prep"].get_feature_names_out()
    importances = rf_best.named_steps["model"].feature_importances_
    print("\n9. TOP FIVE RANDOM FOREST FEATURES")
    for name, value in sorted(zip(names, importances),
                              key=lambda x: x[1], reverse=True)[:5]:
        print(name, round(value, 4))

    lr_best = lr_grid.best_estimator_
    lr_names = lr_best.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_best.named_steps["model"].coef_[0]
    print("\nLOGISTIC COEFFICIENTS")
    for target in ["support_calls_90d", "tenure_months", "n_failed_6m"]:
        matches = [(n, c) for n, c in zip(lr_names, lr_coefs)
                   if n.endswith("__" + target)]
        print(target, matches)

    # Persist selected model and verify exact predictions after reload.
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/churn_model.joblib")
    loaded = joblib.load("outputs/churn_model.joblib")
    original_predictions = model.predict(X_test)
    reloaded_predictions = loaded.predict(X_test)
    print("\n10. RELOAD PREDICTIONS IDENTICAL:",
          np.array_equal(original_predictions, reloaded_predictions))

    # Test scores for Part C and Part D.
    probabilities = loaded.predict_proba(X_test)[:, 1]
    scores = pd.DataFrame({
        "subscriber_id": id_test.values,
        "churn_probability": probabilities,
        "churned": y_test.values
    })
    scores.to_csv("outputs/test_scores.csv", index=False)

    with open("outputs/churn_threshold.txt", "w") as f:
        f.write(str(threshold))

    print("Saved outputs/churn_model.joblib")
    print("Saved outputs/test_scores.csv:", scores.shape)
    print("Saved threshold:", threshold)


if __name__ == "__main__":
    main()
