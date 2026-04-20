import streamlit as st
import pandas as pd
import ast
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- LOAD ----------
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

movies = movies.merge(credits, on="title")
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]
movies.dropna(inplace=True)

# ---------- PROCESS ----------
def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

def convert_cast(text):
    return [i['name'] for i in ast.literal_eval(text)[:3]]

movies['cast'] = movies['cast'].apply(convert_cast)

def fetch_director(text):
    return [i['name'] for i in ast.literal_eval(text) if i['job']=='Director']

movies['crew'] = movies['crew'].apply(fetch_director)

def collapse(L):
    return [i.replace(" ","") for i in L]

for col in ['genres','keywords','cast','crew']:
    movies[col] = movies[col].apply(collapse)

movies['overview'] = movies['overview'].astype(str)

movies['tags'] = movies['overview']
for col in ['genres','keywords','cast','crew']:
    movies['tags'] += " " + movies[col].apply(lambda x: " ".join(x))

movies['tags'] = movies['tags'].apply(lambda x: x.lower())

new_df = movies[['movie_id','title','tags']]

# ---------- VECTOR ----------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)

# ---------- POSTER ----------
# API_KEY = "YOUR_API_KEY"
API_KEY = "al-hXU_Wlvp_3QFjGFLFzEvxolM25r78rJVba0dSbzXrD7"

def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
    data = requests.get(url).json()
    poster_path = data.get('poster_path')
    
    if poster_path:
        return "https://image.tmdb.org/t/p/w500/" + poster_path
    else:
        return ""

# ---------- RECOMMEND ----------
def recommend(movie):
    index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[index]

    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    names = []
    posters = []

    for i in movie_list:
        movie_id = new_df.iloc[i[0]].movie_id
        names.append(new_df.iloc[i[0]].title)
        posters.append(fetch_poster(movie_id))

    return names, posters

# ---------- UI ----------
st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie",
    new_df['title'].values
)

if st.button("Recommend"):
    names, posters = recommend(selected_movie)

    cols = st.columns(5)

    for i in range(5):
        with cols[i]:
            st.text(names[i])
            st.image(posters[i])