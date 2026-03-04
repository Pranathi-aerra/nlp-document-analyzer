from collections import Counter

def tokenize_text(text):
    """
    Tokenize text into words and compute frequency
    """
    words = text.split()

    total_tokens = len(words)
    unique_tokens = len(set(words))

    word_freq = Counter(words)

    return {
        "tokens": words,
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "word_freq": word_freq
    }