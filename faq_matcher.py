import json
import os
import numpy as np
from nlp_processor import preprocess_text

# Try to import scikit-learn components
SKLEARN_AVAILABLE = False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    print("Warning: scikit-learn is not installed. Similarity matching will use fallback manual TF-IDF.")


class FallbackTfidfMatcher:
    """
    A pure Python implementation of TF-IDF and Cosine Similarity.
    Used if scikit-learn is not installed or fails.
    """
    def __init__(self):
        self.vocabulary = {}
        self.idf = {}
        self.doc_vectors = []
        self.doc_lengths = []
        
    def fit_transform(self, documents):
        # 1. Build vocabulary and count doc frequencies
        doc_count = len(documents)
        df = {}
        
        # Tokenize documents
        tokenized_docs = [doc.split() for doc in documents]
        
        for doc in tokenized_docs:
            unique_words = set(doc)
            for word in unique_words:
                df[word] = df.get(word, 0) + 1
                
        # 2. Build vocabulary mapping and calculate IDF
        self.vocabulary = {word: idx for idx, word in enumerate(df.keys())}
        for word, count in df.items():
            # Standard IDF formula: log(N / df) + 1
            self.idf[word] = np.log(doc_count / count) + 1.0
            
        # 3. Create document TF-IDF vectors
        self.doc_vectors = []
        for doc in tokenized_docs:
            vector = {}
            # Count term frequencies (TF)
            tf = {}
            for word in doc:
                tf[word] = tf.get(word, 0) + 1
                
            # Calculate TF-IDF
            for word, freq in tf.items():
                if word in self.vocabulary:
                    word_idx = self.vocabulary[word]
                    vector[word_idx] = freq * self.idf[word]
            
            # Compute Euclidean length of the vector for normalization
            length = np.sqrt(sum(val**2 for val in vector.values()))
            self.doc_vectors.append(vector)
            self.doc_lengths.append(length if length > 0 else 1.0)
            
    def transform_query(self, query):
        tokens = query.split()
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
            
        query_vector = {}
        for word, freq in tf.items():
            if word in self.vocabulary:
                word_idx = self.vocabulary[word]
                query_vector[word_idx] = freq * self.idf[word]
                
        length = np.sqrt(sum(val**2 for val in query_vector.values()))
        return query_vector, (length if length > 0 else 1.0)
        
    def compute_similarity(self, query_vector, query_length):
        similarities = []
        for idx, doc_vector in enumerate(self.doc_vectors):
            doc_len = self.doc_lengths[idx]
            
            # Compute dot product
            dot_product = 0.0
            for word_idx, val in query_vector.items():
                if word_idx in doc_vector:
                    dot_product += val * doc_vector[word_idx]
                    
            similarity = dot_product / (query_length * doc_len)
            similarities.append(similarity)
        return similarities


class FAQMatcher:
    def __init__(self, faq_file_path=None, faq_data=None):
        self.faqs = []
        self.corpus = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self.fallback_matcher = None
        
        if faq_file_path and os.path.exists(faq_file_path):
            self.load_from_file(faq_file_path)
        elif faq_data:
            self.update_dataset(faq_data)

    def load_from_file(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.update_dataset(data)
        except Exception as e:
            print(f"Error loading FAQ file: {e}")
            self.faqs = []
            self.corpus = []

    def update_dataset(self, faq_data):
        self.faqs = faq_data
        self.corpus = []
        
        # Prepare corpus from FAQs
        for item in self.faqs:
            q = item.get("question", "")
            tags = " ".join(item.get("tags", []))
            cat = item.get("category", "")
            
            # Process question and tags
            processed_q = preprocess_text(q)
            processed_tags = preprocess_text(tags)
            processed_cat = preprocess_text(cat)
            
            # Combine them for TF-IDF representation, giving the question more weight by repeating it
            combined_doc = f"{processed_q} {processed_q} {processed_tags} {processed_cat}"
            self.corpus.append(combined_doc)
            
        # Fit vectorizer or initialize fallback
        if len(self.corpus) > 0:
            if SKLEARN_AVAILABLE:
                self.vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b') # Support single letter tokens
                self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)
            else:
                self.fallback_matcher = FallbackTfidfMatcher()
                self.fallback_matcher.fit_transform(self.corpus)

    def find_match(self, user_query, threshold=0.15):
        """
        Finds the closest matching FAQ.
        Returns:
            dict: {
                "matched": bool,
                "question": str,
                "answer": str,
                "category": str,
                "score": float,
                "faq_item": dict
            }
        """
        if not self.faqs or len(self.corpus) == 0:
            return {
                "matched": False,
                "question": "",
                "answer": "No FAQs loaded in the database yet.",
                "category": "",
                "score": 0.0,
                "faq_item": None
            }
            
        # Preprocess the query
        processed_query = preprocess_text(user_query)
        
        # If query is completely empty after preprocessing, return unmatched
        if not processed_query.strip():
            return {
                "matched": False,
                "question": "",
                "answer": "I didn't quite catch that. Could you please rephrase your question or add more details?",
                "category": "",
                "score": 0.0,
                "faq_item": None
            }
            
        # Compute similarities
        if SKLEARN_AVAILABLE and self.vectorizer is not None:
            query_vector = self.vectorizer.transform([processed_query])
            similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        elif self.fallback_matcher is not None:
            q_vec, q_len = self.fallback_matcher.transform_query(processed_query)
            similarities = self.fallback_matcher.compute_similarity(q_vec, q_len)
        else:
            similarities = [0.0] * len(self.faqs)
            
        # Find best match
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        
        best_faq = self.faqs[best_idx]
        
        if best_score >= threshold:
            return {
                "matched": True,
                "question": best_faq.get("question", ""),
                "answer": best_faq.get("answer", ""),
                "category": best_faq.get("category", ""),
                "score": best_score,
                "faq_item": best_faq
            }
        else:
            # Match is too weak, but return the closest for debug purposes
            return {
                "matched": False,
                "question": best_faq.get("question", ""),
                "answer": "I'm sorry, I couldn't find a high-confidence answer to that. Could you try asking in a different way? Alternatively, you can browse all categories in the sidebar.",
                "category": best_faq.get("category", ""),
                "score": best_score,
                "faq_item": best_faq
            }


if __name__ == "__main__":
    # Test script for matching
    matcher = FAQMatcher(faq_file_path="faqs.json")
    
    test_queries = [
        "how do i charge them wirelessly?",
        "reset buds",
        "can i connect both my phone and pc?",
        "what is the refund policy?",
        "where is my order?" # should fail threshold
    ]
    
    print("Testing FAQ matching:")
    print("-" * 50)
    for q in test_queries:
        res = matcher.find_match(q)
        print(f"Query: '{q}'")
        print(f"Matched: {res['matched']} (Score: {res['score']:.4f})")
        print(f"Q: {res['question']}")
        print(f"A: {res['answer']}")
        print()
