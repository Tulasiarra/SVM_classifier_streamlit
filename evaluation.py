import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import(
accuracy_score,
confusion_matrix,
classification_report
)

df=pd.read_csv(
"heart.csv"
)

X=df.drop(
"target",
axis=1
)

y=df["target"]

X_train,X_test,y_train,y_test=(

train_test_split(
X,
y,
test_size=.2,
random_state=42
)

)

scaler=pickle.load(
open(
"scaler.pkl",
"rb"
)
)

model=pickle.load(
open(
"model.pkl",
"rb"
)
)

X_test=scaler.transform(
X_test
)

pred=model.predict(
X_test
)

print(
"Accuracy:",
accuracy_score(
y_test,
pred
)
)

print(
confusion_matrix(
y_test,
pred
)
)

print(
classification_report(
y_test,
pred
)
)