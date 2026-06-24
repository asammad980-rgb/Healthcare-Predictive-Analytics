import pandas as pd
df = pd.read_csv("diabetes.csv")
print(df.head())
print(df.info())
print(df.describe())

print(df.isnull().sum())

from sklearn.preprocessing import StandardScaler
X=df.drop("Outcome",axis=1)
y=df["Outcome"]
scaler=StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.2,random_state=42)
model = LogisticRegression()
model.fit(X_train,y_train)

from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
print("Accuracy:",accuracy_score(y_test,y_pred))

importance = pd.DataFrame({
    "Features":X.columns,
    "Importance":model.coef_[0]
})
print(importance.sort_values(
    by="Importance",
    ascending=False
))

df.to_csv("healthcare_analysis.csv",index=False)
print("File Saved Successfully!")