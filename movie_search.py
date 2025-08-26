import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model globally
model = SentenceTransformer('all-MiniLM-L6-v2')

# Global fallback dataset (for assignment/demo use)
try:
    df_global = pd.read_csv("movies.csv")
    embeddings_global = model.encode(df_global['plot'].tolist(), convert_to_tensor=False)
except FileNotFoundError:
    df_global, embeddings_global = None, None

def search_movies(query, top_n=5, df=None, embeddings=None):
    """
    Semantic search for movies based on plot similarity.
    Works with provided df+embeddings or falls back to global dataset.
    """
    if df is None:
        df = df_global
        embeddings = embeddings_global
    
    if df is None or embeddings is None:
        raise ValueError("No dataset available. Please provide df and embeddings or add movies.csv")

    query_emb = model.encode([query], convert_to_tensor=False)
    similarities = cosine_similarity([query_emb[0]], embeddings)[0]
    df_copy = df.copy()
    df_copy['similarity'] = similarities
    results = df_copy.sort_values(by='similarity', ascending=False).head(top_n)
    return results[['title', 'plot', 'similarity']]
