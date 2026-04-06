# Book Recommendation System

A machine learning-based web application for personalized book recommendations using Streamlit.

## Features

- Collaborative Filtering (user-based and item-based)
- Content-Based Filtering
- Matrix Factorization with SVD
- Interactive Streamlit web interface
- Data preprocessing and cleaning
- Model evaluation with precision, recall, F1-score

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Place your dataset in the `data/` folder
4. Run the application: `streamlit run src/app.py`

## Dataset

This project uses the Book-Crossing dataset or similar from Kaggle. Place the CSV files in the `data/` directory.

## Usage

1. Start the Streamlit app
2. Search for a book or select preferences
3. Get personalized recommendations

## Project Structure

- `data/`: Dataset files
- `src/`: Source code
  - `app.py`: Streamlit application
  - `data_preprocessing.py`: Data cleaning and preprocessing
  - `model.py`: Recommendation models
- `models/`: Saved trained models
- `notebooks/`: Jupyter notebooks for exploration