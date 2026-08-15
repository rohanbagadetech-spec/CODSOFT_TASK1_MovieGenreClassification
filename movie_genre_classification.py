# ==========================================================
# CODSOFT Machine Learning Internship
# Task 1 - Movie Genre Classification

# Name : Rohan Suresh Bagade
# ==========================================================


# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

import os

print("Current Working Directory:")
print(os.getcwd())

train_data = pd.read_csv(
    "data/train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "Genre", "Description"]
)

print("Dataset Loaded Successfully!")




# Display the first 5 rows of the dataset

print("\nFirst 5 Rows of the Dataset:")
print(train_data.head())


# Shape of dataset
print("\nShape of Dataset:")
print(train_data.shape)

# Column names
print("\nColumn Names:")
print(train_data.columns)

# Dataset information
print("\nDataset Information:")
print(train_data.info())



# Check for missing values
print("\nMissing Values:")
print(train_data.isnull().sum())

# Check for duplicate rows
print("\nDuplicate Rows:")
print(train_data.duplicated().sum())



# ==========================================
# Genre Distribution
# ==========================================

print("\nNumber of Movies in Each Genre:\n")

genre_counts = train_data["Genre"].value_counts()

print(genre_counts)


# ==========================================
# Visualize Genre Distribution
# ==========================================

plt.figure(figsize=(12,6))

genre_counts.plot(kind="bar")

plt.title("Number of Movies in Each Genre")
plt.xlabel("Genre")
plt.ylabel("Number of Movies")

plt.xticks(rotation=90)

plt.tight_layout()

plt.show()

import re

def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# Apply the cleaning function to the Description column
train_data["Clean_Description"] = train_data["Description"].apply(clean_text)

# Display original and cleaned descriptions
print(train_data[["Description", "Clean_Description"]].head())

# ============================================
# Convert Text into Numerical Features (TF-IDF)
# ============================================

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)

X = tfidf.fit_transform(train_data["Clean_Description"])
y = train_data["Genre"]

print("\nShape of TF-IDF Matrix:")
print(X.shape)



# ======================================================
# Split Dataset into Training and Testing Data
# ======================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nDataset Split Successful!")
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape :", X_test.shape)

# ======================================================
# Train the Machine Learning Model
# ======================================================

model = MultinomialNB()

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# ======================================================
# Make Predictions
# ======================================================

y_pred = model.predict(X_test)

print("\nPredictions Completed Successfully!")

# ======================================================
# Calculate Accuracy
# ======================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")
# ======================================================
# Classification Report
# ======================================================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))


# ======================================================
# Test the Model with a New Movie Description
# ======================================================

new_movie = [
    "A group of astronauts travel through space and discover an alien civilization on a distant planet."
]

# Clean the new description
cleaned_movie = [clean_text(new_movie[0])]

# Convert the text into TF-IDF features
movie_features = tfidf.transform(cleaned_movie)

# Predict the genre
predicted_genre = model.predict(movie_features)

print("\nNew Movie Description:")
print(new_movie[0])

print("\nPredicted Genre:")
print(predicted_genre[0])


# ======================================================
# Logistic Regression Model
# ======================================================

from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(
    max_iter=1000
)

logistic_model.fit(X_train, y_train)

print("\nLogistic Regression Model Training Completed!")

# Make predictions using Logistic Regression

logistic_pred = logistic_model.predict(X_test)

print("\nLogistic Regression Predictions Completed!")

# Calculate Logistic Regression Accuracy

logistic_accuracy = accuracy_score(y_test, logistic_pred)

print("\nLogistic Regression Accuracy:")
print(f"{logistic_accuracy * 100:.2f}%")


#classification report for logistic regression
from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))


#Confusion Matrix
from sklearn.naive_bayes import MultinomialNB

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

#native bayes accuracy
from sklearn.metrics import accuracy_score

nb_accuracy = accuracy_score(y_test, nb_pred)

print("Naive Bayes Accuracy:", nb_accuracy*100)


#Support Vector Machine (SVM) Model
from sklearn.svm import LinearSVC

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_pred)

print("SVM Accuracy:", svm_accuracy*100)


#confusion matrix for logistic regression
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted Genre")
plt.ylabel("Actual Genre")
plt.title("Confusion Matrix - Logistic Regression")

plt.show()


#logistic regression classification report
import pickle

# Save Logistic Regression model
with open("movie_genre_classifier.pkl", "wb") as file:
    pickle.dump(model, file)

# Save TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("Model Saved Successfully!")


## Load the model and vectorizer for future use
'''with open("movie_genre_classifier.pkl", "rb") as file:
    loaded_model = pickle.load(file)            

with open("tfidf_vectorizer.pkl", "rb") as file:
    loaded_vectorizer = pickle.load(file)'''


# ======================================================
# Final Movie Genre Prediction
# ======================================================

new_movie = input("\nEnter a movie description: ")

# Clean the movie description
cleaned_movie = clean_text(new_movie)

# Convert the description into TF-IDF features
movie_features = tfidf.transform([cleaned_movie])

# Predict the genre using the best model
predicted_genre = logistic_model.predict(movie_features)

print("\nPredicted Movie Genre:")
print(predicted_genre[0])
