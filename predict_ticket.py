import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("customer_support_tickets.csv")

# Train Category Model
X = df["Ticket Description"].astype(str)
y_category = df["Ticket Type"]

vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

category_model = LogisticRegression(max_iter=1000)
category_model.fit(X_vec, y_category)

# Train Priority Model
y_priority = df["Ticket Priority"]

priority_model = LogisticRegression(max_iter=1000)
priority_model.fit(X_vec, y_priority)

# User Input
ticket = input("Enter Support Ticket: ")

ticket_vec = vectorizer.transform([ticket])

predicted_category = category_model.predict(ticket_vec)[0]
predicted_priority = priority_model.predict(ticket_vec)[0]

print("\n===== Prediction Result =====")
print("Ticket:", ticket)
print("Predicted Category:", predicted_category)
print("Predicted Priority:", predicted_priority)