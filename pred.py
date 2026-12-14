from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Load data ----------
# train.csv must be in the same folder as this script
DATA_PATH = Path(__file__).parent / "train.csv"
df = pd.read_csv(DATA_PATH)

# ---------- Feature engineering ----------
df = df.drop(columns=["Name", "PassengerId"])

# Split Cabin (deck/num/side); num is dropped for now
df[["deck", "num", "side"]] = df["Cabin"].str.split("/", expand=True)
df = df.drop(columns=["Cabin", "num"])

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)

X = df.drop(columns=["Transported"])
y = df["Transported"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# ---------- Preprocessing ----------
num_cols = ["Age", *spend_cols, "TotalSpend"]
cat_cols = ["HomePlanet", "Destination", "CryoSleep", "VIP", "deck", "side"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols),
])

# ---------- Final model: Logistic Regression ----------
model = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression()),
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Validation accuracy:", accuracy_score(y_test, y_pred))

# ---------- Cross-validation comparison ----------
models = {
    "LogisticRegression": LogisticRegression(),
    "RandomForest": RandomForestClassifier(random_state=0),
}

for name, m in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", m)])
    scores = cross_val_score(pipe, X, y, cv=5)
    print(f"{name} CV accuracy: {scores.mean():.4f}")