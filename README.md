# 🎬 Movie Recommendation System

## 📌 Overview

This project is a **Content-Based Movie Recommendation System** that suggests similar movies based on user input. It uses movie metadata such as genres, keywords, cast, and director to compute similarity.

---

## 🚀 Features

- Recommend top 5 similar movies
- Uses NLP techniques for feature extraction
- Cosine similarity for accurate recommendations
- Clean and efficient data preprocessing

---

## 🧠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn

---

## 📊 Dataset

- TMDB 5000 Movies Dataset
- TMDB 5000 Credits Dataset

---

## ⚙️ How It Works

1. Load and merge movie & credits dataset
2. Extract important features:
   - Genres
   - Keywords
   - Cast (Top 3 actors)
   - Director
3. Convert text data into numerical vectors using **CountVectorizer**
4. Compute similarity using **Cosine Similarity**
5. Recommend top 5 similar movies

---

## 📐 Formula Used

Cosine Similarity:

cosine_similarity(A, B) = (A · B) / (|A| × |B|)
