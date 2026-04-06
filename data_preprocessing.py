import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

class DataPreprocessor:
    def __init__(self, books_path, ratings_path, users_path=None):
        self.books_path = books_path
        self.ratings_path = ratings_path
        self.users_path = users_path

    def _read_csv(self, path):
        """Read a CSV with auto delimiter detection for semicolon or comma."""
        if not path or not pd.io.common.file_exists(path):
            raise FileNotFoundError(path)

        for sep in [';', ',']:
            try:
                df = pd.read_csv(path, sep=sep, encoding='latin-1', on_bad_lines='skip')
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass

        # fallback to default comma
        return pd.read_csv(path, sep=',', encoding='latin-1', on_bad_lines='skip')

    def load_data(self):
        """Load the datasets."""
        self.books = self._read_csv(self.books_path)
        self.ratings = self._read_csv(self.ratings_path)

        if self.users_path:
            self.users = self._read_csv(self.users_path)

    def clean_data(self):
        """Clean and normalize columns across formats."""
        # Standardize book columns
        if 'ISBN' in self.books.columns and 'Book-Title' in self.books.columns:
            self.books = self.books.rename(columns={
                'Book-Title': 'bookTitle',
                'Book-Author': 'bookAuthor',
                'Year-Of-Publication': 'yearOfPublication',
                'Image-URL-S': 'imageUrlS',
                'Image-URL-M': 'imageUrlM',
                'Image-URL-L': 'imageUrlL'
            })
        elif {'ISBN', 'bookTitle', 'bookAuthor', 'yearOfPublication'}.issubset(self.books.columns):
            self.books = self.books.rename(columns={
                'ISBN': 'ISBN',
                'bookTitle': 'bookTitle',
                'bookAuthor': 'bookAuthor',
                'yearOfPublication': 'yearOfPublication'
            })

        required_book_cols = ['ISBN', 'bookTitle', 'bookAuthor', 'yearOfPublication']
        for c in required_book_cols:
            if c not in self.books.columns:
                raise ValueError(f"Missing required book column: {c}")

        # Dropping image columns if present
        to_drop = [x for x in ['imageUrlS', 'imageUrlM', 'imageUrlL'] if x in self.books.columns]
        if to_drop:
            self.books = self.books.drop(columns=to_drop)

        # Convert year
        self.books['yearOfPublication'] = pd.to_numeric(self.books['yearOfPublication'], errors='coerce')
        self.books = self.books[(self.books['yearOfPublication'] > 0) & (self.books['yearOfPublication'] <= 2025)]

        # Standardize rating columns
        if 'User-ID' in self.ratings.columns and 'Book-Rating' in self.ratings.columns:
            self.ratings = self.ratings.rename(columns={'User-ID': 'userID', 'Book-Rating': 'bookRating'})
        elif {'userID', 'ISBN', 'bookRating'}.issubset(self.ratings.columns):
            pass
        else:
            raise ValueError('Ratings file has unexpected columns')

        self.ratings = self.ratings.rename(columns={
            'ISBN': 'ISBN'
        })

        # Remove invalid/implicit ratings (0)
        self.ratings['bookRating'] = pd.to_numeric(self.ratings['bookRating'], errors='coerce')
        self.ratings = self.ratings.dropna(subset=['bookRating'])
        self.ratings = self.ratings[self.ratings['bookRating'] != 0]

        # Merge
        self.merged_data = pd.merge(self.ratings, self.books, on='ISBN', how='inner')

        # ensure userID is numeric
        self.merged_data['userID'] = pd.to_numeric(self.merged_data['userID'], errors='coerce')
        self.merged_data = self.merged_data.dropna(subset=['userID'])
        self.merged_data['userID'] = self.merged_data['userID'].astype(int)

    def encode_features(self):
        """Encode categorical features"""
        self.label_encoder = LabelEncoder()
        self.merged_data['author_encoded'] = self.label_encoder.fit_transform(self.merged_data['bookAuthor'].astype(str))

        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.merged_data['bookTitle'].astype(str))

    def get_user_item_matrix(self):
        """Create user-item rating matrix"""
        self.user_item_matrix = self.merged_data.pivot_table(
            index='userID',
            columns='ISBN',
            values='bookRating'
        ).fillna(0)

        return self.user_item_matrix

    def preprocess(self):
        """Run full preprocessing pipeline"""
        self.load_data()
        self.clean_data()
        self.encode_features()
        return self.get_user_item_matrix()