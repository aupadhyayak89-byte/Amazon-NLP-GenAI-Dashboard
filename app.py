import streamlit as st
import pandas as pd
import joblib
from dotenv import load_dotenv
from collections import Counter

from src.retriever import Retriever
from src.chatbot import Chatbot

# --------------------
# LOAD ENV
# --------------------
load_dotenv()

# --------------------
# PAGE CONFIG
# --------------------
st.set_page_config(page_title="Amazon Review Dashboard", layout="wide")

# --------------------
# CUSTOM STYLING
# --------------------
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
h1 {
    color: #1f2937;
    font-weight: 700;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.05);
}
.section {
    margin-top: 30px;
}
[data-testid="stChatMessage"] {
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------
# HEADER
# --------------------
st.title("🛍️ Amazon Review Intelligence Dashboard")
st.markdown("""
### 📊 Transforming Customer Feedback into Insights  
Understand what customers love, hate, and expect — powered by AI.
""")

# --------------------
# SENTIMENT FUNCTION
# --------------------
def get_sentiment(score):
    if score >= 4:
        return "positive"
    elif score == 3:
        return "neutral"
    else:
        return "negative"

# --------------------
# LOAD DATA
# --------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Reviews.csv")
    
    # 🔥 Performance optimization
    df = df.sample(4000, random_state=42)

    df['clean_text'] = df['Text'].str.lower()
    df['sentiment'] = df['Score'].apply(get_sentiment)

    return df

df = load_data()

# --------------------
# LOAD MODEL
# --------------------
@st.cache_resource
def load_model():
    vectorizer = joblib.load("models/vectorizer.pkl")
    return vectorizer

vectorizer = load_model()

retriever = Retriever(df, vectorizer)
bot = Chatbot(retriever)

# --------------------
# SIDEBAR FILTER
# --------------------
st.sidebar.title("🔍 Filters")

selected_sentiment = st.sidebar.selectbox(
    "Sentiment",
    ["All", "positive", "neutral", "negative"]
)

if selected_sentiment != "All":
    filtered_df = df[df['sentiment'] == selected_sentiment]
else:
    filtered_df = df

# --------------------
# KPI CARDS
# --------------------
st.markdown("## 📌 Key Metrics")

col1, col2, col3 = st.columns(3)

def kpi_card(title, value):
    st.markdown(f"""
    <div class="card">
        <h4>{title}</h4>
        <h2>{value}</h2>
    </div>
    """, unsafe_allow_html=True)

with col1:
    kpi_card("📦 Total Reviews", len(filtered_df))

with col2:
    kpi_card("⭐ Avg Rating", round(filtered_df['Score'].mean(), 2))

with col3:
    positive_pct = round((filtered_df['sentiment'] == 'positive').mean()*100, 2)
    kpi_card("😊 Positive %", f"{positive_pct}%")

st.markdown("---")

# --------------------
# CHARTS
# --------------------
st.markdown("## 📊 Insights Overview")

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Sentiment Distribution")
    st.bar_chart(filtered_df['sentiment'].value_counts())
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Ratings Distribution")
    st.bar_chart(filtered_df['Score'].value_counts())
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# --------------------
# TOP COMPLAINTS
# --------------------
def get_top_complaints(df):
    negative_reviews = df[df['sentiment'] == 'negative']['clean_text']
    words = " ".join(negative_reviews).split()
    common_words = Counter(words).most_common(10)
    return pd.DataFrame(common_words, columns=['Word', 'Frequency'])

st.markdown("## 🚨 Key Customer Issues")

complaints_df = get_top_complaints(filtered_df)

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.dataframe(complaints_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.bar_chart(complaints_df.set_index("Word"))
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# --------------------
# SAMPLE REVIEWS
# --------------------
st.markdown("## 📝 Customer Voices")

st.markdown('<div class="card">', unsafe_allow_html=True)

for _, row in filtered_df.sample(3).iterrows():
    st.markdown(f"""
    **Review:** {row['Text'][:200]}...  
    **Sentiment:** {row['sentiment']}
    """)
    st.markdown("---")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# --------------------
# CHAT SECTION
# --------------------
st.markdown("## 🤖 AI Insights Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box
if prompt := st.chat_input("Ask something like 'What are main complaints?'"):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Analyzing customer feedback..."):
            response = bot.ask(prompt)
            st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})