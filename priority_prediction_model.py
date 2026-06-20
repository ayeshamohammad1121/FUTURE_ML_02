import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("customer_support_tickets.csv")

# Remove missing values
df = df.dropna(subset=["Ticket Description", "Ticket Priority"])

# Input
X = df["Ticket Description"].astype(str)

# Output
y = df["Ticket Priority"].astype(str)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Results
print("Priority Prediction Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))