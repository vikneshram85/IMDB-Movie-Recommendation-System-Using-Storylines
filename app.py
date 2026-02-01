import streamlit as st
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- PAGE CONFIG ---
st.set_page_config(page_title="Pro Movie Recommender", page_icon="🪄", layout="wide")

# --- DATA LOADING (Cached) ---
@st.cache_resource
def load_resources():
    # 1. Load data
    df = pd.read_csv("imdb_final_nlp_ready.csv")
    df['processed_storyline'] = df['processed_storyline'].fillna('')
    
    # 2. Advanced TF-IDF: Using N-Grams (1,2) to capture phrases
    # This is much better for "Magical School" type searches
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['processed_storyline'])
    
    # 3. NLTK Downloads
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('wordnet')
    
    return df, tfidf, tfidf_matrix

df, tfidf, tfidf_matrix = load_resources()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# --- PREPROCESSING FUNCTION ---
def clean_query(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    cleaned = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(cleaned)

# --- UI DESIGN ---
st.title("🧙‍♂️ Smart Movie Recommendation Engine")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Describe your Movie Idea")
    user_input = st.text_area("Plot description:", 
                              placeholder="e.g., A wizard boy at a magical academy...", 
                              height=200)
    search_button = st.button("Generate Recommendations")

with col2:
    if search_button and user_input.strip():
        # Clean and Transform
        cleaned_input = clean_query(user_input)
        query_vec = tfidf.transform([cleaned_input])
        
        # Calculate Similarity
        scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
        
        # Get top 5
        top_indices = scores.argsort()[-5:][::-1]
        
        # --- DEBUG: WHAT IS THE AI THINKING? ---
        # Find which words in the user's input had the highest TF-IDF weight
        feature_names = tfidf.get_feature_names_out()
        words_in_query = query_vec.toarray().flatten()
        top_words_idx = words_in_query.argsort()[-3:][::-1]
        detected_keywords = [feature_names[i] for i in top_words_idx if words_in_query[i] > 0]
        
        st.subheader("AI Insight")
        st.write(f"The engine is prioritizing these concepts: **{', '.join(detected_keywords)}**")
        st.markdown("---")

        # --- DISPLAY RESULTS ---
        st.subheader("Top 5 Matches")
        for i in top_indices:
            match_percent = scores[i] * 100
            if match_percent > 0:
                with st.expander(f"{df.iloc[i]['Movie Name']} — Match: {match_percent:.1f}%"):
                    st.write(f"**Original Plot:** {df.iloc[i]['Storyline']}")
            else:
                st.warning("No relevant matches found in the database.")
                break
    elif search_button:
        st.error("Please enter some text first!")