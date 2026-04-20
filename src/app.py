import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#  s1 load data
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

# merge data
movies=movies.merge(credits,on="title")
# important column
movies=movies[['movie_id','title','overview','genres','keywords','cast','crew']]
# drop null values column
movies.dropna(inplace=True)
# convert string -> list
def convert(text):
    L=[]
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

movies['genres']=movies['genres'].apply(convert)
movies['keywords']=movies['keywords'].apply(convert)

# get top 3 actors
def convert_cast(text):
    L=[]
    for i in ast.literal_eval(text)[:3]:
        L.append(i['name'])
    return L

movies['cast']=movies['cast'].apply(convert_cast)

# get director
def fetch_director(text):
    L=[]
    for i in ast.literal_eval(text):
        if i['job']=='Director':
            L.append(i['name'])
    return L

movies['crew']=movies['crew'].apply(fetch_director)
# def remove space
def collapse(L):
    return [i.replace(" ","")for i in L]

movies['genres'] = movies['genres'].apply(collapse)
movies['keywords'] = movies['keywords'].apply(collapse)
movies['cast'] = movies['cast'].apply(collapse)
movies['crew'] = movies['crew'].apply(collapse)

# convert anything to string properly
movies['overview'] = movies['overview'].astype(str)
movies['tags'] = movies['overview']

for col in ['genres', 'keywords', 'cast', 'crew']:
    movies['tags'] += " " + movies[col].apply(lambda x: " ".join(x))

# lowercase
movies['tags'] = movies['tags'].apply(lambda x: x.lower())

# Final dataframe
new_df = movies[['movie_id','title','tags']]

# Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# similarity
similarity=cosine_similarity(vectors)

# recommendation function
def recommend(movie):
    movie = movie.lower()

    # safer matching
    matches = new_df[new_df['title'].str.lower() == movie]

    if matches.empty:
        print("Movie not found.")
        return

    movie_index = matches.index[0]
    distances = similarity[movie_index]

    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    print(f"\nRecommendations for {movie.title()}:\n")
    for i in movie_list:
        print(new_df.iloc[i[0]].title)

# Test
# recommend("Avatar")
inp=input("Enter Movie name: ").strip()
recommend(inp)