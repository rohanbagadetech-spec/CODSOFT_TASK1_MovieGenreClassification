# 🎬 Movie Genre Classification using Machine Learning

## 📌 Project Overview

This project is developed as part of my **CodSoft Machine Learning Internship – Task 1**.

The goal of this project is to predict the **genre of a movie** based on its plot/description using **Natural Language Processing (NLP)** and **Machine Learning**.

The project uses **TF-IDF Vectorization** to convert movie descriptions into numerical features and a **Machine Learning classification model** to predict the genre.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- VS Code
- Git & GitHub

---

## 📂 Dataset

The dataset contains **54,214 movie records** with the following columns:

- `ID` – Movie title
- `Genre` – Movie genre
- `Description` – Movie plot/description

The dataset contains multiple genres such as:

- Drama
- Documentary
- Comedy
- Short
- Horror
- Thriller
- Action
- Western
- Sci-Fi
- Romance
- Crime
- Animation
- Fantasy
- and more.

---

## 🔄 Project Workflow

1. Load the movie dataset
2. Explore the dataset
3. Clean the movie descriptions
4. Convert text to lowercase
5. Remove punctuation and numbers
6. Apply TF-IDF Vectorization
7. Split the dataset into training and testing data
8. Train the Machine Learning model
9. Evaluate the model
10. Predict the genre of a new movie description
11. Save the trained model and TF-IDF vectorizer

---

## 🧠 Machine Learning

### TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) converts movie descriptions into numerical feature vectors.

The project uses:

```text
Maximum Features = 5000
Stop Words = English
