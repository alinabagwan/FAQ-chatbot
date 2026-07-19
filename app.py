import streamlit as st
import pandas as pd
import json
import os
from faq_matcher import FAQMatcher, SKLEARN_AVAILABLE
from nlp_processor import preprocess_text, NLTK_AVAILABLE

# Page Config
st.set_page_config(
    page_title="AeroStream Pro FAQ Chatbot",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium CSS Styling
st.markdown("""
<style>
    /* Gradient Title card */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        padding: 30px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        border: 1px solid #475569;
    }
    .main-header h1 {
        margin: 0;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        background: linear-gradient(to right, #38bdf8, #a5f3fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        margin: 10px 0 0 0;
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
    }
    
    /* Sidebar header logo container */
    .sidebar-header {
        text-align: center;
        padding: 10px 0;
        margin-bottom: 20px;
    }
    
    /* Custom FAQ browse container */
    .faq-browse-card {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 10px;
    }
    
    /* Similarity Score badges */
    .score-badge {
        font-size: 0.8rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 9999px;
        color: white;
        display: inline-block;
        margin-bottom: 8px;
    }
    .badge-high {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }
    .badge-mid {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    .badge-low {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
    }
    
    /* Quick query pill styling */
    .stButton>button {
        border-radius: 20px !important;
        border: 1px solid #38bdf8 !important;
        background-color: transparent !important;
        color: #38bdf8 !important;
        font-weight: 500 !important;
        transition: all 0.2s ease-in-out !important;
    }
    .stButton>button:hover {
        background-color: #38bdf8 !important;
        color: #0f172a !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.4) !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session States
if 'matcher' not in st.session_state:
    # Use default faqs.json if it exists, otherwise initialize empty
    default_faq_path = "faqs.json"
    if os.path.exists(default_faq_path):
        st.session_state.matcher = FAQMatcher(faq_file_path=default_faq_path)
    else:
        st.session_state.matcher = FAQMatcher()

if 'messages' not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 Hello! I am the **AeroStream Pro FAQ Assistant**.\n\nAsk me anything about our wireless earbuds: pairing, troubleshooting, touch controls, battery charging, or warranty terms! Or select a category in the sidebar to browse our FAQs.",
            "debug": None
        }
    ]

# Callback to handle quick prompt buttons
def send_quick_prompt(prompt_text):
    st.session_state.pending_query = prompt_text


# Sidebar UI
with st.sidebar:
    # Logo container
    st.markdown('<div class="sidebar-header">', unsafe_allow_html=True)
    if os.path.exists("logo.jpg"):
        st.image("logo.jpg", use_container_width=True)
    st.markdown('<h3>AeroStream Pro</h3>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.divider()
    
    # NLP Engine status panel
    with st.expander("🛠️ NLP Engine Status", expanded=False):
        st.write(f"**Preprocessor:** {'NLTK (WordNet)' if NLTK_AVAILABLE else 'Fallback (Regex Stemmer)'}")
        st.write(f"**Vectorization:** {'Scikit-Learn (TF-IDF)' if SKLEARN_AVAILABLE else 'Fallback (Pure Python TF-IDF)'}")
        st.caption("The system automatically runs fallbacks if packages are not installed, ensuring 100% uptime.")

    # File uploader for custom FAQs
    st.write("### 📂 Load FAQ Dataset")
    uploaded_file = st.file_uploader(
        "Upload custom FAQ (.json or .csv)",
        type=["json", "csv"],
        help="Upload a JSON file containing a list of FAQs, or a CSV file with 'question' and 'answer' columns."
    )
    
    if uploaded_file is not None:
        try:
            faq_data = []
            if uploaded_file.name.endswith('.json'):
                faq_data = json.load(uploaded_file)
            elif uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                # Normalize columns
                df.columns = [col.lower().strip() for col in df.columns]
                
                # Check required columns
                if 'question' not in df.columns or 'answer' not in df.columns:
                    st.error("CSV must contain 'question' and 'answer' columns.")
                else:
                    for _, row in df.iterrows():
                        tags = []
                        if 'tags' in df.columns and pd.notna(row['tags']):
                            tags = [t.strip() for t in str(row['tags']).split(',')]
                        
                        faq_data.append({
                            "category": str(row.get('category', 'Custom')),
                            "question": str(row['question']),
                            "answer": str(row['answer']),
                            "tags": tags
                        })
            
            if faq_data:
                st.session_state.matcher.update_dataset(faq_data)
                st.success(f"Loaded {len(faq_data)} FAQs successfully!")
                # Reset chat on dataset change
                if st.button("Reset Chat with New FAQs"):
                    st.session_state.messages = [
                        {
                            "role": "assistant",
                            "content": f"👋 I have re-configured my brain with **{len(faq_data)} new FAQs** from your uploaded file. Ask me questions based on the new dataset!",
                            "debug": None
                        }
                    ]
                    st.rerun()
        except Exception as e:
            st.error(f"Error parsing file: {e}")
            
    st.divider()
    
    # Configuration controls
    st.write("### ⚙️ Matching Configuration")
    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.05,
        max_value=0.80,
        value=0.18,
        step=0.01,
        help="Determines how strict the matching algorithm is. Lower values match easier but can include false matches. Higher values require closer wording."
    )
    
    show_debug = st.checkbox("Show NLP Matching Debug Details", value=False)
    
    st.divider()

    # Browse panel
    st.write("### 📖 Browse FAQs by Category")
    if st.session_state.matcher.faqs:
        # Group FAQs by Category
        categories = list(set([item.get("category", "General") for item in st.session_state.matcher.faqs]))
        selected_cat = st.selectbox("Select Category", ["All"] + sorted(categories))
        
        filtered_faqs = st.session_state.matcher.faqs
        if selected_cat != "All":
            filtered_faqs = [item for item in filtered_faqs if item.get("category") == selected_cat]
            
        for index, item in enumerate(filtered_faqs[:10]): # Limit to 10 for performance
            with st.expander(item.get("question", "")):
                st.write(item.get("answer", ""))
                if item.get("tags"):
                    st.caption(f"Tags: {', '.join(item.get('tags'))}")
        if len(filtered_faqs) > 10:
            st.caption(f"*Showing 10 of {len(filtered_faqs)} questions in category.*")
    else:
        st.info("No FAQs in the database to browse.")

    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "👋 Let's start fresh. How can I help you today?",
                "debug": None
            }
        ]
        st.rerun()


# Main UI Dashboard
# Header card
st.markdown("""
<div class="main-header">
    <h1>AeroStream Pro FAQ Assistant</h1>
    <p>Smart, NLP-powered customer support chatbot. Ask questions in natural language.</p>
</div>
""", unsafe_allow_html=True)

# Layout: Main columns
col_chat, col_info = st.columns([7, 3])

with col_info:
    # Sidebar quick instructions and chips
    st.markdown("### 💡 Quick Prompts")
    st.write("Click any of the common questions below to ask the chatbot directly:")
    
    quick_prompts = [
        "How do I pair my earbuds?",
        "Only one earbud is working",
        "Does the case support wireless charging?",
        "What is the warranty policy?",
        "How long does the battery last?"
    ]
    
    for prompt in quick_prompts:
        if st.button(prompt, use_container_width=True, key=f"btn_{prompt}"):
            send_quick_prompt(prompt)
            
    st.divider()
    
    st.markdown("### 🔍 Preprocessing Example")
    sample_text = st.text_input("Test NLP Preprocessor", "How do I factory-reset my earbuds?")
    if sample_text:
        processed = preprocess_text(sample_text)
        st.code(f"Original:  {sample_text}\nTokens:    {processed}", language="text")

with col_chat:
    # Chat display container
    chat_container = st.container()
    
    # Display chat history
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                # Show debug metrics if checked and available
                if show_debug and msg.get("debug") is not None:
                    debug = msg["debug"]
                    score = debug.get("score", 0.0)
                    matched_q = debug.get("matched_question", "")
                    tokens = debug.get("tokens", "")
                    
                    # Determine badge style
                    badge_class = "badge-low"
                    if score >= threshold + 0.15:
                        badge_class = "badge-high"
                    elif score >= threshold:
                        badge_class = "badge-mid"
                        
                    st.markdown(f"""
                    <div style="background-color: #1e293b; padding: 12px; border-radius: 8px; border: 1px dashed #334155; margin-top: 8px;">
                        <span class="score-badge {badge_class}">Similarity Score: {score:.4f}</span>
                        <div style="font-size: 0.85rem; color: #94a3b8;">
                            <b>Preprocessed Query:</b> <code>{tokens}</code><br/>
                            <b>Closest Database Match:</b> "{matched_q}"
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    # Input handling
    user_input = st.chat_input("Type your question here (e.g. 'Can I use them in the gym?')...")
    
    # Check if a quick prompt button was clicked
    if 'pending_query' in st.session_state and st.session_state.pending_query:
        user_input = st.session_state.pending_query
        st.session_state.pending_query = None # Reset
        
    if user_input:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input, "debug": None})
        
        # Match using FAQMatcher
        with st.spinner("Analyzing query and searching FAQs..."):
            result = st.session_state.matcher.find_match(user_input, threshold=threshold)
            
        # Compile response
        response = result["answer"]
        
        # Prepare debug metrics
        debug_info = {
            "score": result["score"],
            "matched_question": result["question"],
            "tokens": preprocess_text(user_input)
        }
        
        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response)
            
            # Show debug metrics inline if requested
            if show_debug:
                score = debug_info["score"]
                badge_class = "badge-low"
                if score >= threshold + 0.15:
                    badge_class = "badge-high"
                elif score >= threshold:
                    badge_class = "badge-mid"
                    
                st.markdown(f"""
                <div style="background-color: #1e293b; padding: 12px; border-radius: 8px; border: 1px dashed #334155; margin-top: 8px;">
                    <span class="score-badge {badge_class}">Similarity Score: {score:.4f}</span>
                    <div style="font-size: 0.85rem; color: #94a3b8;">
                        <b>Preprocessed Query:</b> <code>{debug_info['tokens']}</code><br/>
                        <b>Closest Database Match:</b> "{debug_info['matched_question']}"
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        # Append to history
        st.session_state.messages.append({"role": "assistant", "content": response, "debug": debug_info})
        st.rerun()
