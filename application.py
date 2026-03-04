import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda
from langchain_nvidia_ai_endpoints import ChatNVIDIA
import os

st.markdown("""
<style>

/* background */
.stApp {
    background: linear-gradient(180deg,#ECEAF6,#DDE7F1);
}

/* TITRE */
.main-title{
    font-size:100px;
    font-weight:900;
    color:#5B4FD6;
    text-align:center;
    margin-bottom:10px;
}

/* subtitle */
.subtitle{
    font-size:20px;
    text-align:center;
    color:#4A3FBF;
    margin-bottom:30px;
}

/* bouton centré */
.stButton{
    display:flex;
    justify-content:center;
}

/* bouton style */
.stButton>button{
    background:#7A6FF0;
    color:white;
    border-radius:12px;
    height:50px;
    width:160px;
    font-size:16px;
    border:none;
}

.stButton>button:hover{
    background:#6458E6;
}

/* blocs résultats */
.result-card{
    background:#F3F2FD;   /* couleur claire */
    padding:25px;
    border-radius:18px;
    border:2px solid #6F65E8;  /* contour violet */
    margin-bottom:30px;
}

/* titre sentence */
.sentence-title{
    font-size:24px;
    font-weight:700;
    color:#4A3FBF;
}

/* labels */
.label{
    font-weight:700;
    color:#4A3FBF;
}

/* texte */
.result-card p{
    font-size:17px;
    color:#333399;
}
/* label Your sentence */
.stTextInput label{
    color:#5B4FD6 !important;
    font-weight:700;
    font-size:18px;
}

/* contour de la zone de saisie */
.stTextInput{
    border:2px solid #6F65E8;
    border-radius:12px;
    padding:6px;
}

/* champ texte */
.stTextInput input{
    border:none !important;
    outline:none;
}

/* effet quand on clique */
.stTextInput:focus-within{
    border:2px solid #5B4FD6;
    box-shadow:0 0 6px rgba(91,79,214,0.4);
}
</style>
""", unsafe_allow_html=True)

os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY")
llm = ChatNVIDIA(model="meta/llama-3.1-8b-instruct")

def split_sentences(text):
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return sentences

parser = StrOutputParser()

# Prompt templates
sentiment_template = ChatPromptTemplate.from_template("""In a single word, either 'positive' or 'negative', \
provide the overall sentiment of the following piece of text: {text}""")

main_topic_template = ChatPromptTemplate.from_template("""Identify and state, as concisely as possible, the main topic \
of the following piece of text. Only provide the main topic and no other helpful comments. Text: {text}""")

followup_template = ChatPromptTemplate.from_template("""What is an appropriate and interesting followup question that would help \
me learn more about the provided text? Only supply the question. Text: {text}""")


output_formatter = RunnableLambda(lambda responses: (
    f"Statement: {responses['statement']}\n"
    f"Overall sentiment: {responses['sentiment']}\n"
    f"Main topic: {responses['main_topic']}\n"
    f"Followup question: {responses['followup']}\n"
))

prep_for_template = RunnableLambda(lambda text: {"text": text})
sentiment_chain = sentiment_template | llm | parser
main_topic_chain = main_topic_template | llm | parser
followup_chain = followup_template | llm | parser

# Parallel chain
parallel_chain = RunnableParallel({
    "sentiment": sentiment_chain,
    "main_topic": main_topic_chain,
    "followup": followup_chain,
    "statement": RunnableLambda(lambda x: x['text'])
})

chain = prep_for_template | parallel_chain 
# Streamlit UI
st.markdown('<p class="main-title">AI Text Analyzer</p>', unsafe_allow_html=True)
st.markdown(
'<p class="subtitle">Analyze sentiment, detect the topic and generate follow-up questions.</p>',
unsafe_allow_html=True
)

user_input = st.text_input("Your sentence")
col1, col2, col3 = st.columns([1,1,1])

with col2:
    analyze = st.button("Analyze")

if analyze:

    if user_input:

        sentences = split_sentences(user_input)

        for i, sentence in enumerate(sentences, start=1):

            result = chain.invoke(sentence)

            st.markdown(f"""
            <div class="result-card">

            <p class="sentence-title">Sentence {i}</p>

            <p><span class="label">Sentence:</span> {sentence}</p>

            <p><span class="label">Sentiment:</span> {result["sentiment"]}</p>

            <p><span class="label">Main Topic:</span> {result["main_topic"]}</p>

            <p><span class="label">Follow-up Question:</span> {result["followup"]}</p>

            </div>
            """, unsafe_allow_html=True)