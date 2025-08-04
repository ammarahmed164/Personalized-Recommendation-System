"""
🎬 Movie Recommendation System using MovieLens 100k
👨‍💻 Method: User-User Collaborative Filtering
📦 Dataset: MovieLens 100k (u.data + u.item)
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Step 1: Load datasets
# u.data = user_id, item_id, rating, timestamp
# u.item = item_id, movie title, etc.
columns = ['user_id', 'item_id', 'rating', 'timestamp']
ratings = pd.read_csv('https://files.grouplens.org/datasets/movielens/ml-100k/u.data', sep='\t', names=columns)

movie_titles = pd.read_csv(
    'https://files.grouplens.org/datasets/movielens/ml-100k/u.item',
    sep='|', encoding='latin-1', header=None, usecols=[0, 1],
    names=['item_id', 'title']
)

# Merge ratings with movie titles
df = pd.merge(ratings, movie_titles, on='item_id')

# Step 2: Create user-movie matrix
user_movie_matrix = df.pivot_table(index='user_id', columns='title', values='rating').fillna(0)

# Step 3: Compute cosine similarity between users
user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

# Step 4: Pick a user to recommend for
target_user = 1

# Step 5: Find similar users
similar_users = user_similarity_df[target_user].sort_values(ascending=False)
similar_users = similar_users.drop(target_user)  # exclude self

# Step 6: Get movies rated by similar users that target user hasn’t watched
movies_watched = user_movie_matrix.loc[target_user]
movies_to_recommend = pd.Series(dtype='float64')

for sim_user in similar_users.index:
    sim_score = similar_users[sim_user]
    user_ratings = user_movie_matrix.loc[sim_user]

    for movie in user_ratings.index:
        if movies_watched[movie] == 0 and user_ratings[movie] > 0:
            if movie not in movies_to_recommend:
                movies_to_recommend[movie] = user_ratings[movie] * sim_score
            else:
                movies_to_recommend[movie] += user_ratings[movie] * sim_score

# Step 7: Recommend top 3 movies
recommended_movies = movies_to_recommend.sort_values(ascending=False).head(3)

# Step 8: Show recommendations
print(f"\n🎥 Top 3 Movie Recommendations for User {target_user}:\n")
for i, movie in enumerate(recommended_movies.index, 1):
    print(f"{i}. {movie}")


