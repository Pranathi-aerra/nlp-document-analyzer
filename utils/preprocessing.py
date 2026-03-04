import re

# manually defined stopwords (safe & offline)
STOPWORDS = {
    "a","an","the","and","or","but","if","while","is","are","was","were",
    "to","of","in","on","for","with","as","by","at","from","that","this",
    "it","be","has","have","had","do","does","did","not","no","so","such",
    "can","will","just","than","then","too","very"
}

def preprocess_text(text):
   
    # lowercase
    text = text.lower()

    # remove punctuation & numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # remove stopwords
    words = text.split()
    filtered_words = [w for w in words if w not in STOPWORDS]

    return " ".join(filtered_words)