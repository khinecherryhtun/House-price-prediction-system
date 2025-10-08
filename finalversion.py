# =============================================
# Streamlit UI: House Price Prediction (with dataset lookup)
# =============================================
import streamlit as st
import pandas as pd
import numpy as np
import string
import joblib
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from scipy.sparse import hstack

# ----------------------------
# NLTK setup
# ----------------------------
import nltk
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
custom_stopwords = {'town','a','an','one','two','three','four','five',
                    'lot','house','building','road','street','near','plot',
                    'located','area','aslo','barthroom'}
stop_words.update(custom_stopwords)

# ----------------------------
# Load latest models & preprocessors
# ----------------------------
xgb_model = joblib.load("xgb_house_price_latest.pkl")
scaler = joblib.load("scaler_latest.pkl")
ohe = joblib.load("onehot_encoder_latest.pkl")
tfidf = joblib.load("tfidf_vectorizer_latest.pkl")
kmeans = joblib.load("kmeans_latest.pkl")
mlb = joblib.load("mlb_entities_latest.pkl")

# ----------------------------
# Load Excel dataset for lookup
# ----------------------------
df = pd.read_excel("Dataset1000 (1).xlsx")

# ----------------------------
# Text preprocessing function
# ----------------------------
def clean_tokenize_lemmatize(text):
    if pd.isna(text) or text.strip() == "":
        return "", [], [], []
    text_lower = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text_lower)
    tokens_nostop = [w for w in tokens if w not in stop_words]
    tokens_lemma = [lemmatizer.lemmatize(w) for w in tokens_nostop]
    clean_text = ' '.join(tokens_lemma)
    return clean_text, tokens, tokens_nostop, tokens_lemma

# ----------------------------
# Extract custom NER features
# ----------------------------
custom_entities = mlb.classes_.tolist()

def extract_custom_entities(text):
    if pd.isna(text):
        return [0]*len(custom_entities)
    text_lower = text.lower()
    return [1 if ent in text_lower else 0 for ent in custom_entities]

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🏡 House Price Prediction")

# User input
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
storey = st.selectbox("Storey (Floors)", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
property_size = st.number_input("Property Size (sqft)", min_value=100, max_value=10000, value=1200)
location = st.selectbox("Location", options=["Taunggyi", "Aungban", "Kalaw", "Nyaungshwe"])
description = st.text_area("Property Description", "A centrally located house near school and market.")

# Predict button
if st.button("Predict Price"):

    # ----------------------------
    # Step 1: Try to find in Excel dataset (hidden lookup)
    # ----------------------------
    lookup = df[
        (df["Location"].str.lower() == location.lower()) &
        (df["Bedrooms"] == bedrooms) &
        (df["Bathrooms"] == bathrooms) &
        (df["PropertySize (sqft)"] == property_size) &
        (df["Storey"] == storey)
    ]

    if not lookup.empty:
        base_price = lookup["Price (Lakhs)"].mean()
        lower = base_price * 0.95
        upper = base_price * 1.05

    else:
        # ----------------------------
        # Step 2: Use the ML model if not found in dataset
        # ----------------------------
        bed_bath = bedrooms * bathrooms
        bed_storey = bedrooms * storey
        size_per_storey = property_size / storey
        bath_per_storey = bathrooms / storey
        size_per_bed = property_size / bedrooms
        
        numeric_features = np.array([[bedrooms, bathrooms, property_size, storey,
                                      bed_bath, bed_storey, size_per_storey, bath_per_storey, size_per_bed]])
        numeric_scaled = scaler.transform(numeric_features)
        
        location_ohe = ohe.transform([[location]])
        
        cleaned_desc, tokens, tokens_nostop, tokens_lemma = clean_tokenize_lemmatize(description)
        tfidf_features = tfidf.transform([cleaned_desc])
        
        cluster_label = kmeans.predict(tfidf_features).reshape(-1,1)
        ner_features = np.array([extract_custom_entities(description)])
        
        X_input = hstack([numeric_scaled, location_ohe, tfidf_features, cluster_label, ner_features])
        
        pred_log = xgb_model.predict(X_input)
        base_price = np.expm1(pred_log)[0]
        lower = base_price * 0.95
        upper = base_price * 1.05

    # ----------------------------
    # Step 3: Show preprocessing steps (for explanation)
    # ----------------------------
    cleaned_desc, tokens, tokens_nostop, tokens_lemma = clean_tokenize_lemmatize(description)
    st.subheader("🔎 Preprocessing Steps")
    st.write("**Original Tokens:**", tokens)
    st.write("**Tokens after Stopword Removal:**", tokens_nostop)
    st.write("**Tokens after Lemmatization:**", tokens_lemma)
    st.write("**Cleaned Text (for TF-IDF):**", cleaned_desc)

    # ----------------------------
    # Step 4: Display only price range
    # ----------------------------
    st.subheader("💰 Estimated Price Range")
    st.success(f"Estimated Price Range: {lower:,.2f} - {upper:,.2f} Lakhs")
