import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv('D:\college\sem 6\PLAC\gemstone.csv')

features = ['carat', 'cut', 'color', 'clarity', 'depth', 'table', 'x', 'y', 'z']
target = 'price'


cat_cols = ['cut', 'color', 'clarity']
df_encoded = pd.get_dummies(df[features], columns=cat_cols)

X = df_encoded
y = df[target]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


score = model.score(X_test, y_test)
print('Model R^2 score:', score)
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)


sample = X_test.iloc[0:1]
pred = model.predict(sample)
print('Sample prediction:', pred)
