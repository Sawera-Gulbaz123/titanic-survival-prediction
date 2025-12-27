import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

df = pd.read_csv('data/titanic.csv')

# print(df.head())

# #will tell us about missing values i.e. what cleaning will be needed later on
# print(df.info())

# #statistical measures
# print(df.describe())

# #missing values per column
# print(df.isnull().sum())

df=df.drop(columns=["Cabin"])

df["Age"]=df["Age"].fillna(df["Age"].median())

df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])
df.head()


# sns.countplot(x="Survived", data=df)
# plt.title("Survive count")
# plt.show()

# sns.countplot(x="Sex", hue="Survived", data=df)
# plt.title("Survival on the basis of gender")
# plt.show()

# sns.countplot(x="Pclass", hue="Survived", data=df)
# plt.title("Survival and classes")
# plt.show()

# sns.histplot(df["Age"],bins=30,kde=True)
# plt.title("Age distribution")
# plt.show()

# sns.boxplot(x="Survived", y="Age", data=df)
# plt.title("Age vs Survival")
# plt.show()

# sns.boxplot(x="Survived", y="Fare", data=df)
# plt.title("Fare vs Survival")
# plt.show()

#Dropping the useless columns
df=df.drop(columns=["PassengerId","Name","Ticket"])

#Binary Encoding
df["Sex"]=df["Sex"].map({"male": 0,"female": 1})

#One-Hot Encoding
df=pd.get_dummies(df, columns=["Embarked"], drop_first=True)

scaler=StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])


#separating features and label(target)
X=df.drop("Survived", axis=1)
y=df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model=LogisticRegression()#empty brain
model.fit(X_train, y_train) #learnt the patterns

#predicting
y_predict=model.predict(X_test)


#checking the accuracy
accuracy=accuracy_score(y_test, y_predict)
# print(accuracy)

cm=confusion_matrix(y_test, y_predict)
# print("Confusion Matrix:", cm)



# Save trained model
joblib.dump(model, "titanic_model.pkl")

# Save scaler
joblib.dump(scaler, "scaler.pkl")


feature_order = X.columns.tolist()
print("Feature order:", feature_order)

joblib.dump(feature_order, "feature_order.pkl")
