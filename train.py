import os
import sys
sys.path.append('..')

from data_preprocessing import DataPreprocessor
from model import RecommendationModel
import pickle

def main():
    # Paths to datasets with fallback to root CSV names
    books_path = '../data/BX-Books.csv'
    ratings_path = '../data/BX-Book-Ratings.csv'
    users_path = '../data/BX-Users.csv'

    if not (os.path.exists(books_path) and os.path.exists(ratings_path) and os.path.exists(users_path)):
        books_path = '../Books.csv'
        ratings_path = '../Ratings.csv'
        users_path = '../Users.csv'

    if not (os.path.exists(books_path) and os.path.exists(ratings_path)):
        print("Dataset files not found. Place either data/BX-Books.csv, data/BX-Book-Ratings.csv, data/BX-Users.csv or Books.csv, Ratings.csv, Users.csv at repo root.")
        return

    print("Loading and preprocessing data...")
    preprocessor = DataPreprocessor(books_path, ratings_path, users_path)
    user_item_matrix = preprocessor.preprocess()

    print("Initializing recommendation model...")
    model = RecommendationModel(user_item_matrix, preprocessor.merged_data)

    print("Training SVD model (fast, fewer components)...")
    model.matrix_factorization_svd(n_factors=20)

    print("Attempting Surprise SVD training (optional)")
    try:
        model.train_surprise_svd()
    except Exception as e:
        print("Surprise training skipped or failed:", e)

    print("Models trained and saved successfully!")

if __name__ == "__main__":
    main()