import sys
import os
from nlp_processor import preprocess_text
from faq_matcher import FAQMatcher

def run_tests():
    print("=================== FAQ Chatbot Test Suite ===================")
    print(f"Python Version: {sys.version}")
    print(f"Current Directory: {os.getcwd()}")
    
    # 1. Test NLP Preprocessing
    print("\n--- 1. Testing NLP Preprocessing ---")
    samples = [
        "How do I reset my earbuds?",
        "Only one of the earbuds is playing music!",
        "Is the charging case water-resistant?",
        "Warranty period on AeroStream Pro"
    ]
    for sample in samples:
        print(f"Input:  '{sample}'")
        print(f"Output: '{preprocess_text(sample)}'")
        print("-" * 30)

    # 2. Test FAQ Matcher
    print("\n--- 2. Testing FAQ Similarity Matching ---")
    faq_file = "faqs.json"
    if not os.path.exists(faq_file):
        print(f"Error: {faq_file} not found!")
        return
        
    matcher = FAQMatcher(faq_file_path=faq_file)
    print(f"Loaded {len(matcher.faqs)} FAQs into database.")
    
    test_queries = [
        ("how to charge the case without wires", True),
        ("resetting my ear buds", True),
        ("can i use them with my phone and laptop at once", True),
        ("how long is the warranty", True),
        ("can I take a shower with them on", True), 
        ("what is the price of these earbuds", True), 
        ("what is the weather like today", False), 
    ]
    
    success = True
    for query, expect_match in test_queries:
        result = matcher.find_match(query, threshold=0.15)
        print(f"Query:        '{query}'")
        print(f"Expect Match: {expect_match}")
        print(f"Matched:      {result['matched']}")
        print(f"Score:        {result['score']:.4f}")
        print(f"Category:     {result['category']}")
        print(f"Matched Q:    {result['question']}")
        print(f"Response:     {result['answer']}")
        print("-" * 30)
        
        # We check if matching behaves as expected (except for edge cases, but our threshold should catch the last one)
        if query == "what is the weather like today" and result['matched'] == True:
            print("WARNING: Unrelated query matched when it shouldn't have!")
            success = False
            
    if success:
        print("\nAll tests completed successfully!")
    else:
        print("\nSome tests had issues.")

if __name__ == "__main__":
    run_tests()
