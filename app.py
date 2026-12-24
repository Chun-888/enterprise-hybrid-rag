import tempfile
import streamlit as st
from rag_engine import ingest_pdf, ask_question

st.set_page_config(page_title="Enterprise SOP & Policy AI", page_icon="📄")
st.title("📄 Company Policy & SOP Assistant (RAG)")
st.caption("Upload any PDF (e.g., Employment Act, HR Handbook, Technical Manual) and ask grounded questions with page citations.")

with st.sidebar:
    st.header("1. Upload Knowledge Base")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    if uploaded_file and st.button("Index Document"):
        with st.spinner("Chunking & generating vector embeddings..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                num_chunks = ingest_pdf(tmp.name)
            st.success(f"Indexed {num_chunks} vector chunks into ChromaDB!")

st.header("2. Ask a Question")
question = st.text_input("Example: How many days of annual leave am I entitled to after 2 years?")

if st.button("Ask AI") and question:
    with st.spinner("Searching vector database & verifying citations..."):
        result = ask_question(question)
        st.subheader("Answer")
        st.write(result.answer)
        
        col1, col2 = st.columns(2)
        col1.metric("Confidence", result.confidence)
        col2.metric("Source Pages", ", ".join(map(str, result.citations)) if result.citations else "None")
