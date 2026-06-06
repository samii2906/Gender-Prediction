import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/gender_names_dataset.csv")

# Features and target
X = df["Name"]
y = df["Gender"]

# Better text vectorization
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1,3))

X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Better classification model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy * 100)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/gender_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("Model Saved Successfully!")