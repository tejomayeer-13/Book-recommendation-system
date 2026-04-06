import streamlit as st
import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from model import RecommendationModel
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Page configuration
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# Load data and models
@st.cache_data
def load_data():
    # Dataset paths: prefer data/BX-* but fallback to root names if present
    books_path = 'data/BX-Books.csv'
    ratings_path = 'data/BX-Book-Ratings.csv'
    users_path = 'data/BX-Users.csv'

    if not (os.path.exists(books_path) and os.path.exists(ratings_path) and os.path.exists(users_path)):
        books_path = 'Books.csv'
        ratings_path = 'Ratings.csv'
        users_path = 'Users.csv'

    if not (os.path.exists(books_path) and os.path.exists(ratings_path)):
        st.error("Dataset files not found. Please place data/BX-Books.csv + data/BX-Book-Ratings.csv [+ data/BX-Users.csv] or Books.csv + Ratings.csv [+ Users.csv].")
        return None, None

    preprocessor = DataPreprocessor(books_path, ratings_path, users_path)
    user_item_matrix = preprocessor.preprocess()

    model = RecommendationModel(user_item_matrix, preprocessor.merged_data)

    return preprocessor, model

def show_login():
    st.title("🔐 Login")
    st.write("Please log in to access the Book Recommendation System")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        # Basic authentication logic (replace this with secure auth in production)
        if username == "admin" and password == "password":
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success("Logged in successfully")
            st.experimental_rerun()
        else:
            st.error("Invalid username or password")


def main():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.username = ""

    if not st.session_state.logged_in:
        show_login()
        return

    st.sidebar.markdown(f"### Logged in as: {st.session_state.username}")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.success("Logged out successfully")
        st.experimental_rerun()

    st.title("📚 Book Recommendation System")
    st.markdown("Discover your next favorite book with our ML-powered recommendation engine!")

    # Load data
    preprocessor, model = load_data()
    if preprocessor is None or model is None:
        return

    # Sidebar for navigation
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Choose a page:", ["Home", "Recommendations", "Explore Data", "About"])

    if page == "Home":
        show_home_page(preprocessor)

    elif page == "Recommendations":
        show_recommendations_page(model, preprocessor)

    elif page == "Explore Data":
        show_data_exploration_page(preprocessor)

    elif page == "About":
        show_about_page()

def show_home_page(preprocessor):
    st.header("Welcome to the Book Recommendation System")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Books", len(preprocessor.books))

    with col2:
        st.metric("Total Users", len(preprocessor.merged_data['userID'].unique()))

    with col3:
        st.metric("Total Ratings", len(preprocessor.merged_data))

    st.markdown("""
    ### How it works:
    1. **Data Processing**: We clean and preprocess book data, user ratings, and metadata
    2. **Machine Learning Models**: We use collaborative filtering, content-based filtering, and matrix factorization
    3. **Personalized Recommendations**: Get book suggestions based on your preferences

    ### Features:
    - User-based and Item-based Collaborative Filtering
    - Content-based recommendations using book titles and authors
    - Matrix Factorization with SVD
    - Hybrid recommendation system
    """)

def show_recommendations_page(model, preprocessor):
    st.header("Get Book Recommendations")

    # Input method selection
    input_method = st.radio("How would you like to get recommendations?",
                           ["By User ID", "By Book Title", "By Preferences"])

    method = 'hybrid'
    recommendations = []

    if input_method == "By User ID":
        user_id = st.number_input("Enter User ID:", min_value=1, value=1)
        if st.button("Get Recommendations"):
            with st.spinner("Generating recommendations..."):
                recommendations = model.get_recommendations(user_id=user_id, method='user_cf')

    elif input_method == "By Book Title":
        book_title = st.text_input("Enter a book title you like:")
        if st.button("Get Recommendations"):
            with st.spinner("Generating recommendations..."):
                recommendations = model.get_recommendations(book_title=book_title, method='content')

    elif input_method == "By Preferences":
        genre = st.selectbox("Select preferred genre:", ["Fiction", "Non-Fiction", "Mystery", "Romance", "Science Fiction", "Biography"])
        author = st.text_input("Favorite author (optional):")
        if st.button("Get Recommendations"):
            with st.spinner("Generating recommendations..."):
                # For simplicity, use content-based with genre keywords
                recommendations = model.get_recommendations(book_title=genre, method='content')

    # Display recommendations
    if recommendations:
        st.subheader("Recommended Books:")
        for i, isbn in enumerate(recommendations[:10]):
            book_info = preprocessor.merged_data[preprocessor.merged_data['ISBN'] == isbn]
            if not book_info.empty:
                book = book_info.iloc[0]
                st.write(f"**{i+1}. {book['bookTitle']}** by {book['bookAuthor']}")
                st.write(f"ISBN: {isbn}")
                st.markdown("---")

def show_data_exploration_page(preprocessor):
    st.header("Data Exploration")

    # Popular books
    st.subheader("Most Rated Books")
    popular_books = preprocessor.merged_data.groupby('bookTitle')['bookRating'].count().sort_values(ascending=False).head(10)
    st.bar_chart(popular_books)

    # Top authors
    st.subheader("Top Authors")
    top_authors = preprocessor.merged_data.groupby('bookAuthor')['bookRating'].count().sort_values(ascending=False).head(10)
    st.bar_chart(top_authors)

    # Rating distribution
    st.subheader("Rating Distribution")
    fig, ax = plt.subplots()
    sns.histplot(preprocessor.merged_data['bookRating'], bins=10, ax=ax)
    st.pyplot(fig)

def show_about_page():
    st.header("About This Project")
    st.markdown("""
    This Book Recommendation System is built using:
    - **Python** for backend processing
    - **Streamlit** for the web interface
    - **Scikit-learn** and **Surprise** for machine learning algorithms
    - **Pandas** and **NumPy** for data manipulation

    ### Algorithms Used:
    - Collaborative Filtering (User-based and Item-based)
    - Content-Based Filtering
    - Matrix Factorization (SVD)

    ### Dataset:
    Book-Crossing dataset from Kaggle, containing book information, user ratings, and metadata.

    For more information, check the README.md file.
    """)

if __name__ == "__main__":
    main()