import streamlit as st
import pandas as pd
import numpy as np
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# --- Page Configuration ---
st.set_page_config(page_title="Intelligent Search Engine", layout="wide")

# --- Resource Loading (Cached) ---
@st.cache_resource
def load_resources():
    # Download NLTK resources
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    
    # Load dataset
    df = pd.read_csv('marketing_sample_for_flipkart_com-ecommerce__20191101_20191130__15k_data.csv', 
                     on_bad_lines='warn', encoding='ISO-8859-1')
    
    # Feature Engineering
    df = df[['Product Title', 'Bb Category']].copy()
    df['text'] = df['Product Title'] + " " + df['Bb Category']
    df = df[df['text'].str.len() > 5].copy()
    
    # Preprocessing Setup
    stop_words = set(stopwords.words('english'))
    
    def preprocess(text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in stop_words]
        return " ".join(tokens)
    
    df['clean_text'] = df['text'].apply(preprocess)
    df = df.drop_duplicates(subset=['clean_text']).reset_index(drop=True)
    
    # TF-IDF Setup
    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2)
    tfidf_matrix = vectorizer.fit_transform(df['clean_text'])
    
    # BERT Setup
    model = SentenceTransformer('all-MiniLM-L6-v2')
    doc_embeddings = model.encode(df['clean_text'].tolist(), show_progress_bar=False)
    
    return df, vectorizer, tfidf_matrix, model, doc_embeddings, preprocess

# Load all core logic and data
df, vectorizer, tfidf_matrix, model, doc_embeddings, preprocess = load_resources()

# --- Search Functions ---
def search_tfidf(query, top_k=5):
    query_clean = preprocess(query)
    query_vec = vectorizer.transform([query_clean])
    similarity = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = similarity.argsort()[::-1][:top_k]
    
    results = df.iloc[top_indices].copy()
    results['score'] = similarity[top_indices]
    return results

def search_bert(query, top_k=5):
    query_clean = preprocess(query)
    query_embedding = model.encode([query_clean])
    similarity = cosine_similarity(query_embedding, doc_embeddings)[0]
    top_indices = similarity.argsort()[::-1][:top_k]
    
    results = df.iloc[top_indices].copy()
    results['score'] = similarity[top_indices]
    return results

# --- Streamlit UI ---
st.title("🔍 Intelligent Search Engine")
st.markdown("""
This application allows you to search through a product catalog using two different methods:
- **TF-IDF**: A keyword-based approach that ranks products based on exact word matches.
- **BERT**: A semantic approach that understands the context and meaning behind your search.
""")

# Input section
col1, col2 = st.columns([2, 1])
with col1:
    user_query = st.text_input("Enter your search query:", placeholder="e.g., chocolate milkshake or hair shampoo")
with col2:
    model_choice = st.selectbox("Select Model:", ["TF-IDF (Baseline)", "BERT (Semantic Search)"])

if st.button("Search"):
    if not user_query.strip():
        st.warning("Please enter a query to search.")
    else:
        with st.spinner(f"Searching using {model_choice}..."):
            if model_choice == "TF-IDF (Baseline)":
                results = search_tfidf(user_query)
            else:
                results = search_bert(user_query)
            
        # Display results
        st.subheader(f"Top 5 Results ({model_choice})")
        
        if results.empty or results['score'].max() == 0:
            st.info("No relevant results found.")
        else:
            for i, row in results.iterrows():
                with st.container():
                    score_val = row['score']
                    st.markdown(f"""
                    **{row['Product Title']}**  
                    *Category:* {row['Bb Category']}  
                    *Similarity Score:* :green[{score_val:.4f}]
                    ---
                    """)

# Footer
st.markdown("---")
st.caption("Built with Streamlit, Scikit-learn, and Sentence-Transformers.")
