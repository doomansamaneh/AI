"""Persian BM25, exact cosine search and reciprocal rank fusion for small corpora."""
from collections import Counter
import math
import re
import unicodedata

from .index import read_index
from .provider import unit_vector


def tokenize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = text.translate(str.maketrans('\u064a\u0643\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669',
                                       '\u06cc\u06a901234567890123456789'))
    text = re.sub('[\u064b-\u065f\u0670\u0640]', '', text)
    return re.findall(r'[^\W_]+', text.replace('\u200c', ' '), flags=re.UNICODE)


def bm25(query, texts):
    terms = set(tokenize(query))
    documents = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(doc.values()) for doc in documents]
    average = sum(lengths) / max(len(documents), 1)
    scores = [0.0] * len(documents)
    if not average:
        return scores
    for term in terms:
        frequency = sum(term in doc for doc in documents)
        idf = math.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
        for i, doc in enumerate(documents):
            count = doc[term]
            denominator = count + 1.5 * (1 - 0.75 + 0.75 * lengths[i] / average)
            scores[i] += idf * count * 2.5 / denominator
    return scores


def search(output, query, client=None, mode='hybrid', top_k=5, candidates=30, category=None):
    if mode not in ('hybrid', 'dense', 'bm25') or top_k < 1 or candidates < 1:
        raise ValueError('Invalid search options.')
    candidates = max(candidates, top_k)
    if not query.strip():
        raise ValueError('Query cannot be empty.')
    state, rows = read_index(output, include_vectors=mode != 'bm25')
    if category:
        rows = [r for r in rows if r[0]['category'] == category]
    if not rows:
        return []
    lexical = bm25(query, [meta['text'] for meta, _ in rows])
    dense = [0.0] * len(rows)
    if mode != 'bm25':
        if client is None or client.config.identity != state['profile']:
            raise ValueError('Query model/configuration differs from the published index; rebuild or restore its settings.')
        vector = unit_vector(client.query(query), state['dimensions'])
        dense = [math.fsum(a * b for a, b in zip(vector, stored)) for _, stored in rows]
    scores = {}
    rankings = []
    if mode != 'dense':
        rankings.append(sorted((i for i in range(len(rows)) if lexical[i] > 0),
                               key=lambda i: (-lexical[i], rows[i][0]['id']))[:candidates])
    if mode != 'bm25':
        rankings.append(sorted((i for i in range(len(rows)) if dense[i] > 0),
                               key=lambda i: (-dense[i], rows[i][0]['id']))[:candidates])
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + rank)
    selected = sorted(scores, key=lambda i: (-scores[i], rows[i][0]['id']))[:top_k]
    return [dict(rows[i][0], score=scores[i], bm25_score=lexical[i], cosine_score=dense[i]) for i in selected]
