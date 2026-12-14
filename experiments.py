import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(r"C:\python projects\ML\Spaceship\train.csv")

#print(df.head())
#print(df.info())
#print(df.isnull().sum())

df = df.drop(columns=['Name', 'PassengerId'])
df[['deck', 'num', 'side']] = df['Cabin'].str.split('/', expand=True)
df = df.drop(columns=['Cabin', 'num'])
#print(train.head())

spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
df['TotalSpend'] = df[spend_cols].sum(axis=1)

X = df.drop(columns=['Transported'])
y = df['Transported']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

#---------- columns ----------

num_cols = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalSpend']
age_cols = ['Age']
spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
cat_cols = ['HomePlanet', 'Destination', 'CryoSleep', 'VIP', 'deck', 'side']

num_pip = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

age_pip = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

spend_pip = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p)),
    ('scaler', StandardScaler())
])

cat_pip = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore'))
])

#---------- old transformer ----------

transformer_old = ColumnTransformer([
    ('num', num_pip, num_cols),
    ('cat', cat_pip, cat_cols)
])

#---------- new transformer ----------

transformer = ColumnTransformer([
    ('age', age_pip, age_cols),
    ('spend', spend_pip, spend_cols),
    ('cat', cat_pip, cat_cols)
])

#---------- old predict ----------

for name, tr in [('old', transformer_old), ('log1p', transformer)]:
    X_train_trans = tr.fit_transform(X_train)
    X_test_trans = tr.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_trans, y_train)

    y_pred = model.predict(X_test_trans)
    print(name, 'Accuracy:', accuracy_score(y_test, y_pred))

#---------- new predict ----------

for name, tr in [('old', transformer_old), ('log1p', transformer)]:
    full_pipe = Pipeline([
        ('prep', tr),
        ('model', LogisticRegression())
    ])
    scores = cross_val_score(full_pipe, X, y, cv=5)
    print(name, 'CV Accuracy:', scores.mean())

#---------- model comparison ----------

models = {
    'logreg': LogisticRegression(),
    'rf': RandomForestClassifier(random_state=0)
}

for name, m in models.items():
    full_pipe = Pipeline([
        ('prep', transformer_old),
        ('model', m)
    ])
    scores = cross_val_score(full_pipe, X, y, cv=5)
    print(name, 'CV Accuracy:', scores.mean())