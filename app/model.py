import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

breast_cancer = load_breast_cancer()
X, y = breast_cancer.data, breast_cancer.target

model = RandomForestClassifier()
model.fit(X,y)

joblib.dump(model,'model.joblib')
