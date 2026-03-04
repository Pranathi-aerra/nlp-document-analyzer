from sklearn.feature_extraction.text import TfidfVectorizer

def extract_keywords(text, top_n=10):
  
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text])

    scores = tfidf_matrix.toarray()[0]
    words = vectorizer.get_feature_names_out()

    keyword_scores = list(zip(words, scores))
    keyword_scores = sorted(keyword_scores, key=lambda x: x[1], reverse=True)

    return keyword_scores[:top_n]