import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

nltk.download('stopwords', quiet=True)
print("Loading data...")

# 1. Load the dataset
df = pd.read_csv('email.csv')

# Drop any rows where either the Message OR the Category is missing
df = df.dropna(subset=['Category', 'Message'])

# Clean the category column: force lowercase and strip away invisible spaces
df['Category'] = df['Category'].astype(str).str.lower().str.strip()

# Encode the labels (spam = 1, ham = 0) and ensure they are integers
df['Label'] = df['Category'].map({'spam': 1, 'ham': 0})
df = df.dropna(subset=['Label'])
df['Label'] = df['Label'].astype(int)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower() # Lowercase
    # Replace numbers with a placeholder
    text = re.sub(r'\d+', ' NUM ', text) 
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    words = text.split()
    # Remove stop words and stem
    cleaned_words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    return ' '.join(cleaned_words)

print("Cleaning text (this might take a moment)...")
df['Cleaned_Message'] = df['Message'].apply(clean_text)

# --- FIX 1: Split data BEFORE vectorizing ---
print("Splitting data...")
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['Cleaned_Message'], 
    df['Label'].values, 
    test_size=0.2, 
    random_state=42,
    stratify=df['Label'].values # Ensures the 87/13 split is maintained in both train and test sets
)

print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)

# --- FIX 2: Fit on train, Transform on test. No .toarray() needed ---
X_train = vectorizer.fit_transform(X_train_text) 
X_test = vectorizer.transform(X_test_text)

# --- FIX 3: Add fit_prior=False to combat the 87/13 imbalance ---
print("Training the Naive Bayes model...")
model = MultinomialNB(fit_prior=False) 
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n--- Model Performance ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}  <-- Look here to see how much actual spam was caught")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

print("\nSaving model and vectorizer...")
joblib.dump(model, 'spam_classifier_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("Done! Files saved as .pkl")