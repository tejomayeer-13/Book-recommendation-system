import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import pickle
import os

class RecommendationModel:
    def __init__(self, user_item_matrix, merged_data):
        self.user_item_matrix = user_item_matrix
        self.merged_data = merged_data
        self.models_dir = '../models'
        os.makedirs(self.models_dir, exist_ok=True)

    def collaborative_filtering_user_based(self, user_id, n_recommendations=10):
        """User-based collaborative filtering"""
        if user_id not in self.user_item_matrix.index:
            return []

        user_ratings = self.user_item_matrix.loc[user_id]
        similar_users = cosine_similarity([user_ratings], self.user_item_matrix)[0]
        similar_users_indices = np.argsort(similar_users)[::-1][1:]  # Exclude self

        recommendations = {}
        for idx in similar_users_indices[:10]:  # Top 10 similar users
            similar_user = self.user_item_matrix.index[idx]
            similar_ratings = self.user_item_matrix.loc[similar_user]
            for isbn, rating in similar_ratings.items():
                if rating > 0 and user_ratings[isbn] == 0:
                    if isbn not in recommendations:
                        recommendations[isbn] = 0
                    recommendations[isbn] += rating * similar_users[idx]

        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return [isbn for isbn, _ in sorted_recommendations[:n_recommendations]]

    def collaborative_filtering_item_based(self, isbn, n_recommendations=10):
        """Item-based collaborative filtering"""
        if isbn not in self.user_item_matrix.columns:
            return []

        item_ratings = self.user_item_matrix[isbn]
        similar_items = cosine_similarity(self.user_item_matrix.T, [item_ratings.T])[0]
        similar_items_indices = np.argsort(similar_items)[::-1][1:]  # Exclude self

        recommendations = []
        for idx in similar_items_indices[:n_recommendations]:
            similar_isbn = self.user_item_matrix.columns[idx]
            recommendations.append(similar_isbn)

        return recommendations

    def content_based_filtering(self, book_title, n_recommendations=10):
        """Content-based filtering using book titles"""
        from data_preprocessing import DataPreprocessor  # Assuming tfidf_matrix is available
        # This would need the tfidf_matrix from preprocessor
        # For simplicity, using title similarity
        titles = self.merged_data['bookTitle'].str.lower()
        target_title = book_title.lower()

        similarities = []
        for idx, title in enumerate(titles):
            similarity = self._calculate_string_similarity(target_title, title)
            similarities.append((idx, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)
        recommendations = []
        for idx, _ in similarities[1:n_recommendations+1]:  # Exclude self
            isbn = self.merged_data.iloc[idx]['ISBN']
            recommendations.append(isbn)

        return recommendations

    def _calculate_string_similarity(self, str1, str2):
        """Simple string similarity"""
        words1 = set(str1.split())
        words2 = set(str2.split())
        return len(words1.intersection(words2)) / len(words1.union(words2)) if words1.union(words2) else 0

    def matrix_factorization_svd(self, n_factors=50):
        """Matrix factorization using SVD"""
        svd = TruncatedSVD(n_components=n_factors)
        self.svd_matrix = svd.fit_transform(self.user_item_matrix)
        self.svd_components = svd.components_

        # Save model
        with open(os.path.join(self.models_dir, 'svd_model.pkl'), 'wb') as f:
            pickle.dump(svd, f)

        return self.svd_matrix

    def train_surprise_svd(self):
        """Train SVD using Surprise library (optional feature)."""
        try:
            from surprise import SVD, Dataset, Reader
            from surprise.model_selection import train_test_split
            from surprise import accuracy
        except ImportError:
            print("surprise library not installed; skipping Surprise SVD training.")
            return None

        reader = Reader(rating_scale=(1, 10))
        data = Dataset.load_from_df(self.merged_data[['userID', 'ISBN', 'bookRating']], reader)
        trainset, testset = train_test_split(data, test_size=0.2)

        self.svd_model = SVD()
        self.svd_model.fit(trainset)

        predictions = self.svd_model.test(testset)
        accuracy.rmse(predictions)

        # Save model
        with open(os.path.join(self.models_dir, 'surprise_svd_model.pkl'), 'wb') as f:
            pickle.dump(self.svd_model, f)

        return self.svd_model

    def get_recommendations(self, user_id=None, book_title=None, method='hybrid', n_recommendations=10):
        """Get recommendations using specified method"""
        if method == 'user_cf' and user_id:
            return self.collaborative_filtering_user_based(user_id, n_recommendations)
        elif method == 'item_cf' and book_title:
            # Find ISBN from title
            book_row = self.merged_data[self.merged_data['bookTitle'].str.lower() == book_title.lower()]
            if not book_row.empty:
                isbn = book_row['ISBN'].iloc[0]
                return self.collaborative_filtering_item_based(isbn, n_recommendations)
        elif method == 'content' and book_title:
            return self.content_based_filtering(book_title, n_recommendations)
        elif method == 'hybrid':
            # Combine multiple methods
            recommendations = []
            if user_id:
                recommendations.extend(self.collaborative_filtering_user_based(user_id, n_recommendations//2))
            if book_title:
                recommendations.extend(self.content_based_filtering(book_title, n_recommendations//2))
            return list(set(recommendations))[:n_recommendations]
        else:
            return []