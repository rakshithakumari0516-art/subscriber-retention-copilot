
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.impute import SimpleImputer
import joblib

os.makedirs("outputs", exist_ok=True)

# Load Part A and Part B outputs
subs = pd.read_csv("data/clean/subscribers.csv")
scores = pd.read_csv("outputs/test_scores.csv")

print("Subscribers:", subs.shape)
print("Test scores:", scores.shape)

# ---------------------------------------------------------
# TASK 1: K-MEANS SEGMENTATION
# ---------------------------------------------------------
cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]
X_cluster = subs[cluster_features].copy()

cluster_scaler = StandardScaler()
X_scaled = cluster_scaler.fit_transform(X_cluster)

print("\nK-MEANS RESULTS")
k_results = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    k_results.append({
        "K": k,
        "inertia": km.inertia_,
        "silhouette": sil
    })
    print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

# Choose K=4 based on the assignment's reference profile
CHOSEN_K = 4
kmeans = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42)
cluster_ids = kmeans.fit_predict(X_scaled)
subs["segment_id"] = cluster_ids

# Profile segments using churn only for description
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

# Name highest-churn segment At-Risk and highest-spend Premium
risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
premium_id = int(profile.loc[profile["mean_monthly_recharge"].idxmax(), "segment_id"])

names = {}
for _, row in profile.iterrows():
    sid = int(row["segment_id"])
    if sid == risk_id:
        names[sid] = "At-Risk"
    elif sid == premium_id:
        names[sid] = "Premium"
    elif row["mean_tenure"] >= profile["mean_tenure"].median():
        names[sid] = "Loyal"
    else:
        names[sid] = "Engaged"

subs["segment_name"] = subs["segment_id"].map(names)

print("\nSEGMENT PROFILE")
print(profile.round(3).to_string(index=False))
print("\nSEGMENT NAMES:", names)
print("Cluster IDs are labels only; they do not imply an order.")

# Hand assignment of the new subscriber
new_customer = np.array([[4, 15, 520]])
new_scaled = cluster_scaler.transform(new_customer)
distances = np.linalg.norm(kmeans.cluster_centers_ - new_scaled, axis=1)
nearest_id = int(np.argmin(distances))
predicted_id = int(kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER ASSIGNMENT")
for sid, distance in enumerate(distances):
    print(f"Segment {sid} ({names[sid]}): distance={distance:.4f}")
print("Nearest segment by hand:", nearest_id, names[nearest_id])
print("KMeans predict:", predicted_id, names[predicted_id])
assert nearest_id == predicted_id

segments = subs[["subscriber_id", "segment_id", "segment_name"]]
segments.to_csv("outputs/segments.csv", index=False)
print("\nSaved outputs/segments.csv:", segments.shape)

# ---------------------------------------------------------
# TASK 2: CORRELATION / COLLINEARITY
# ---------------------------------------------------------
corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]
corr = subs[corr_features].corr()
print("\nCORRELATION MATRIX")
print(corr.round(3).to_string())

print("\nPAIRS WITH ABSOLUTE CORRELATION > 0.9")
for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):
        value = corr.iloc[i, j]
        if abs(value) > 0.9:
            print(corr_features[i], "<->", corr_features[j], ":", round(value, 3))

# ---------------------------------------------------------
# TASK 3: NEXT-CYCLE SPEND MODELS
# ---------------------------------------------------------
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]
target = "next_cycle_recharge_inr"

non_churn = subs[subs["churned"] == 0].copy()
spend_data = non_churn[spend_features + [target]].copy()
spend_data = spend_data.replace([np.inf, -np.inf], np.nan)
spend_data = spend_data.dropna(subset=[target])

X = spend_data[spend_features]
y = spend_data[target].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\nSPEND DATA SPLIT:", len(X_train), "train /", len(X_test), "test")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# The brief specifies StandardScaler followed by the estimator.
# Median imputation is included to handle any missing predictor values safely.
def spend_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

linear_model = spend_pipeline(LinearRegression())
linear_model.fit(X_train, y_train)

ridge_search = GridSearchCV(
    spend_pipeline(Ridge()),
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)
ridge_search.fit(X_train, y_train)
best_ridge = ridge_search.best_estimator_

lasso_search = GridSearchCV(
    spend_pipeline(Lasso(max_iter=10000)),
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)
lasso_search.fit(X_train, y_train)
best_lasso = lasso_search.best_estimator_

models = {
    "LinearRegression": linear_model,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

print("\nSPEND MODEL RESULTS")
for model_name, model in models.items():
    pred = model.predict(X_test)
    print(
        model_name,
        "R2=", round(r2_score(y_test, pred), 4),
        "MAE=", round(mean_absolute_error(y_test, pred), 2),
        "RMSE=", round(np.sqrt(mean_squared_error(y_test, pred)), 2)
    )

print("Ridge best alpha:", ridge_search.best_params_["model__alpha"])
print("Ridge CV R2:", round(ridge_search.best_score_, 4))
print("Lasso best alpha:", lasso_search.best_params_["model__alpha"])
print("Lasso CV R2:", round(lasso_search.best_score_, 4))

# Lasso coefficients that are exactly zero
lasso_coefficients = best_lasso.named_steps["model"].coef_
print("\nLASSO ZERO COEFFICIENTS")
for feature, coefficient in zip(spend_features, lasso_coefficients):
    print(feature, "=", coefficient, "ZERO" if coefficient == 0 else "")

# Stability experiment: 5 random 80% subsamples
linear_stability = []
ridge_stability = []
for seed in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=seed)
    y_sample = y_train.loc[X_sample.index]

    lin = spend_pipeline(LinearRegression())
    lin.fit(X_sample, y_sample)
    linear_stability.append(lin.named_steps["model"].coef_[
        spend_features.index("hours_watched_per_week")
    ])

    rid = spend_pipeline(Ridge(alpha=30))
    rid.fit(X_sample, y_sample)
    ridge_stability.append(rid.named_steps["model"].coef_[
        spend_features.index("hours_watched_per_week")
    ])

print("\nCOEFFICIENT STABILITY (population std, ddof=0)")
print("Linear Regression:", np.std(linear_stability, ddof=0))
print("Ridge alpha=30:", np.std(ridge_stability, ddof=0))

# Save best Ridge model for revenue-at-risk and later Part D
joblib.dump(best_ridge, "outputs/spend_ridge_model.joblib")

# ---------------------------------------------------------
# TASK 4: REVENUE AT RISK FOR PART B TEST SUBSCRIBERS
# ---------------------------------------------------------
# Use the best Ridge spend model to predict next-cycle recharge
# for all Part B test subscribers, including subscribers who churned.
test_rows = scores[["subscriber_id", "churn_probability", "churned"]].merge(
    subs, on="subscriber_id", how="left", suffixes=("", "_source")
)

X_priority = test_rows[spend_features].copy()
X_priority = X_priority.replace([np.inf, -np.inf], np.nan)

predicted_spend = best_ridge.predict(X_priority)
test_rows["predicted_next_recharge_inr"] = np.maximum(predicted_spend, 0)
test_rows["revenue_at_risk_inr"] = (
    test_rows["churn_probability"] * test_rows["predicted_next_recharge_inr"]
)
test_rows["segment_name"] = test_rows["subscriber_id"].map(
    subs.set_index("subscriber_id")["segment_name"]
)

priority = test_rows.sort_values(
    "revenue_at_risk_inr", ascending=False
).head(15)

priority = priority[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]]
priority.to_csv("outputs/retention_priority.csv", index=False)

print("\nTOP 15 REVENUE AT RISK")
print(priority.round(2).to_string(index=False))
print("Total top-15 revenue at risk:", round(priority["revenue_at_risk_inr"].sum(), 2))
print("Actually churned in top 15:", int(priority["churned"].sum()))
print("\nPART C OUTPUTS CREATED")
print("outputs/segments.csv:", os.path.exists("outputs/segments.csv"))
print("outputs/retention_priority.csv:", os.path.exists("outputs/retention_priority.csv"))
