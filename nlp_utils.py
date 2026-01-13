import re
import fitz
import docx2txt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import joblib 
import numpy as np

nltk.download("stopwords")
nltk.download("punkt")

sw = set(stopwords.words("english"))

ps = PorterStemmer()

model = joblib.load("nbmodel.pkl")
vectorizer = joblib.load("vectorizer.pkl")
encoder = joblib.load("LEencoder.pkl")


def extract_resume(file):
    if file.name.endswith(".pdf"):
        pdf = fitz.open(stream=file.read(), filetype="pdf")
        text= ""
        for page in pdf:
            text+= page.get_text()
        return text
    elif file.name.endswith(".docx"):
        return docx2txt.process(file)
    else :
        return " "
    
def preprocess(resume):
    resume = re.sub("[^a-zA-Z]"," ",resume)
    text = resume.lower()
    text = text.split()
    text = [words for words in text if words not in sw]
    text = [ps.stem(word) for word in text]
    return " ".join(text)

def predict(resume):
    resume = preprocess(resume)
    vect  =vectorizer.transform([resume]).toarray()
    proba = model.predict_proba(vect)[0]
    top5 = np.argsort(proba)[-5:][::-1]
    top5_jobs = encoder.inverse_transform(top5)
    top5_scores = [round(proba[i],2) for i in top5]
    return list(zip(top5_jobs , top5_scores))