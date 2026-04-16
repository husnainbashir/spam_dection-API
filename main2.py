from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Initialize FastAPI
app = FastAPI(title="Spam Detection API", description="NLP pipeline for classifying messages")

# Load the saved model and vectorizer
model = joblib.load('spam_classifier_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Recreate the cleaning tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

class MessageRequest(BaseModel):
    text: str

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\d+', ' NUM ', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    cleaned_words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(cleaned_words)

@app.post("/predict")
async def predict_spam(request: MessageRequest):
    # 1. Clean the incoming text
    cleaned_data = clean_text(request.text)
    
    # 2. Vectorize the text using the loaded vectorizer
    vectorized_data = vectorizer.transform([cleaned_data]).toarray()
    
    # 3. Predict using the loaded model
    prediction = model.predict(vectorized_data)[0]
    
    # 4. Format the response
    result = "spam" if prediction == 1 else "ham"
    
    return {
        "original_message": request.text,
        "prediction": result
    }