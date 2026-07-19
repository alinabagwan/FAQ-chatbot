import re
import string

# We will try to import NLTK and download the necessary files.
# If NLTK is not available or downloads fail, we fallback gracefully to a standard regex preprocessor.
NLTK_AVAILABLE = False
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    
    # Try downloading resources quietly
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        
        # Verify resources are loaded
        _ = stopwords.words('english')
        _ = WordNetLemmatizer()
        NLTK_AVAILABLE = True
    except Exception as e:
        print(f"Warning: NLTK downloaded resources could not be loaded ({e}). Using fallback processor.")
except ImportError:
    print("Warning: NLTK is not installed. Using fallback processor.")


# Standard list of stopwords for the fallback processor
FALLBACK_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but',
    'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
    'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
    'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't",
    'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


def fallback_preprocess(text):
    """
    Fallback text preprocessor using pure python string manipulation and regex.
    Performs lowercasing, punctuation removal, splitting, stopword removal, and basic suffix stripping.
    """
    if not text:
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Replace punctuation with spaces (excluding apostrophes inside words)
    text = re.sub(r'[^\w\s\']', ' ', text)
    
    # 3. Tokenize by splitting whitespace
    tokens = text.split()
    
    # 4. Clean tokens (remove empty, single letters except 'a' and 'i')
    tokens = [t.strip("'") for t in tokens]
    
    # 5. Stopwords removal
    tokens = [t for t in tokens if t not in FALLBACK_STOPWORDS and len(t) > 1]
    
    # 6. Basic suffix-stripping lemmatization simulation (e.g. plural s/es, ing, ed)
    cleaned_tokens = []
    for token in tokens:
        # Simple stemming rules for basic similarity comparison
        if token.endswith('ies'):
            token = token[:-3] + 'y'
        elif token.endswith('es') and not token.endswith('ees') and not token.endswith('ses'):
            token = token[:-2]
        elif token.endswith('s') and not token.endswith('ss') and not token.endswith('us') and len(token) > 3:
            token = token[:-1]
        elif token.endswith('ing') and len(token) > 5:
            token = token[:-3]
            # Handle double consonants (e.g., resetting -> resett -> reset, running -> runn -> run)
            if len(token) > 3 and token[-1] == token[-2] and token[-1] in 'bdfgmnprst':
                token = token[:-1]
        elif token.endswith('ed') and len(token) > 4:
            token = token[:-2]
            # Handle double consonants (e.g., fitted -> fitt -> fit)
            if len(token) > 3 and token[-1] == token[-2] and token[-1] in 'bdfgmnprst':
                token = token[:-1]
        cleaned_tokens.append(token)
        
    return " ".join(cleaned_tokens)


def nltk_preprocess(text):
    """
    NLTK-based preprocessor.
    Performs tokenization, lowercasing, stopword removal, and lemmatization using WordNet.
    """
    if not text:
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove Stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    
    # Lemmatize (verbs, nouns)
    lemmatizer = WordNetLemmatizer()
    lemmatized = []
    for token in tokens:
        # Lemmatize as noun, then verb
        lemma = lemmatizer.lemmatize(token, pos='n')
        lemma = lemmatizer.lemmatize(lemma, pos='v')
        lemmatized.append(lemma)
        
    return " ".join(lemmatized)


def preprocess_text(text):
    """
    Generic text preprocessor that selects between NLTK and Fallback based on availability.
    """
    if NLTK_AVAILABLE:
        try:
            return nltk_preprocess(text)
        except Exception as e:
            # If NLTK fails dynamically for some reason, use the fallback
            return fallback_preprocess(text)
    else:
        return fallback_preprocess(text)


if __name__ == "__main__":
    # Quick test of preprocessing capabilities
    test_queries = [
        "How do I reset my earbuds?",
        "Only one of the earbuds is playing music",
        "What is included in the package?",
        "Is it waterproof or water-resistant?"
    ]
    
    print(f"NLTK Active: {NLTK_AVAILABLE}")
    print("-" * 50)
    for q in test_queries:
        print(f"Original:  {q}")
        print(f"Processed: {preprocess_text(q)}")
        print()
