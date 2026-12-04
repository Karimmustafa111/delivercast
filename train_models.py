"""Train the two DeliverCast models and save them. Run once: python train_models.py"""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression

df = pd.read_csv("Food_Delivery_Times.csv")

num_cols = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
cat_cols = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]

X = df[num_cols + cat_cols]
y_time = df["Delivery_Time_min"]
y_late = (y_time > 60).astype(int)

# Split first, then fit everything on the training part only (no data leakage)
X_train, X_test, y_time_train, y_time_test, y_late_train, y_late_test = train_test_split(
    X, y_time, y_late, test_size=0.2, random_state=42, stratify=y_late)


def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


eta_model = Pipeline([("prep", make_preprocessor()), ("model", LinearRegression())]).fit(X_train, y_time_train)
delay_model = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression())]).fit(X_train, y_late_train)

joblib.dump(eta_model, "delivercast_eta_model.pkl")
joblib.dump(delay_model, "delivercast_delay_model.pkl")

# Small helper file used to explain predictions ("why this ETA?")
ohe = eta_model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
coef = eta_model.named_steps["model"].coef_
avg, k = {}, len(num_cols)
for col, cats in zip(cat_cols, ohe.categories_):
    freq = X_train[col].value_counts(normalize=True)
    avg[col] = float(sum(coef[k + i] * float(freq.get(c, 0)) for i, c in enumerate(cats)))
    k += len(cats)
json.dump({"avg": avg}, open("model_meta.json", "w"))
print("Saved: delivercast_eta_model.pkl, delivercast_delay_model.pkl, model_meta.json")
