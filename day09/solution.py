import math
from collections import Counter

CORPUS = [
    ("refund my payment please charge", "billing"),
    ("payment failed card charge declined", "billing"),
    ("where is my package shipping delay", "shipping"),
    ("package not delivered shipping late", "shipping"),
]

def tokenize(text):
    """Lowercase, split on non-alphanumeric characters; return list of tokens."""
    raise NotImplementedError

def tfidf(doc, corpus_texts):
    """Return {term: round(tf*idf, 4)} for terms in doc, terms sorted.
    tf = count/total_tokens; idf = log((1+N)/(1+df)) + 1 over corpus_texts."""
    raise NotImplementedError

def cosine(a, b):
    """Cosine similarity of two tf-idf dict vectors, round(.,4); 0.0 if either is empty."""
    raise NotImplementedError

def classify(doc, labeled_corpus):
    """Nearest-centroid-style: return the label of the corpus text with the highest
    cosine similarity to doc; break ties by the alphabetically smallest label."""
    raise NotImplementedError

def tokenize(text):
    tokens = []
    word = ""

    for char in text.lower():
        if char.isalnum():
            word += char
        else:
            if word:
                tokens.append(word)
                word = ""

    if word:
        tokens.append(word)

    return tokens


def tfidf(doc, corpus_texts):
    tokens = tokenize(doc)
    total_tokens = len(tokens)

    if total_tokens == 0:
        return {}

    term_counts = Counter(tokens)
    N = len(corpus_texts)

    result = {}

    for term in sorted(term_counts):
        tf = term_counts[term] / total_tokens

        df = sum(
            1 for text in corpus_texts
            if term in set(tokenize(text))
        )

        idf = math.log((1 + N) / (1 + df)) + 1

        result[term] = round(tf * idf, 4)

    return result


def cosine(a, b):
    if not a or not b:
        return 0.0

    dot_product = sum(
        value * b.get(term, 0)
        for term, value in a.items()
    )

    magnitude_a = math.sqrt(sum(v * v for v in a.values()))
    magnitude_b = math.sqrt(sum(v * v for v in b.values()))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return round(dot_product / (magnitude_a * magnitude_b), 4)


def classify(doc, labeled_corpus):
    if not labeled_corpus:
        return ""

    corpus_texts = [text for text, label in labeled_corpus]

    doc_vector = tfidf(doc, corpus_texts)

    best_label = None
    best_score = -1

    for text, label in labeled_corpus:
        training_vector = tfidf(text, corpus_texts)

        score = cosine(doc_vector, training_vector)

        if (
            score > best_score
            or (score == best_score and label < best_label)
        ):
            best_score = score
            best_label = label

    return best_label

