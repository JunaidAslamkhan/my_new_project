# train_model.py
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Download stopwords once
nltk.download('stopwords')
from nltk.corpus import stopwords

# Load Excel data
df = pd.read_excel("data/movie_reviews.xlsx")

# Basic preprocessing
df['review'] = df['review'].str.lower()
stop_words = set(stopwords.words('english'))
df['review'] = df['review'].apply(lambda x: ' '.join(
    [word for word in x.split() if word not in stop_words]
))

# Vectorize text
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['review'])
y = df['sentiment']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model and vectorizer
with open("app/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("app/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model training complete. Files saved in app/")
