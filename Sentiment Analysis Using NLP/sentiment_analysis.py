import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("reviews.csv")

# Features
X = data["Review"]

# Labels
y = data["Sentiment"]

# Convert text to numerical features
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n=== Sentiment Analysis System ===")
print(f"Model Accuracy: {accuracy*100:.2f}%")

# User input
review = input("\nEnter a customer review:\n")

review_vector = vectorizer.transform([review])

result = model.predict(review_vector)

print(f"\nPredicted Sentiment: {result[0]}")

if result[0] == "Positive":
    print("Customer opinion appears favorable.")
else:
    print("Customer opinion appears unfavorable.")