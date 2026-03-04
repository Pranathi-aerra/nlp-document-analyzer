import re
from collections import Counter

def summarize_text(text, max_sentences=3):
    """
    Generate extractive summary based on word frequency
    """
    # split into sentences
    sentences = re.split(r'(?<=[.!?]) +', text)

    if len(sentences) <= max_sentences:
        return text

    # preprocess words
    words = re.findall(r'\w+', text.lower())
    freq = Counter(words)

    # score sentences
    sentence_scores = {}
    for sentence in sentences:
        sentence_words = re.findall(r'\w+', sentence.lower())
        score = sum(freq[word] for word in sentence_words)
        sentence_scores[sentence] = score

    # select top sentences
    summary_sentences = sorted(
        sentence_scores,
        key=sentence_scores.get,
        reverse=True
    )[:max_sentences]

    return " ".join(summary_sentences)