import os
import streamlit as st
import numpy as np
import requests
from pypdf import PdfReader
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# 1. Page Configuration
st.set_page_config(
    page_title="Local Document RAG Q&A System",
    page_icon="📚",
    layout="centered"
)

# 2. Load token from .env or Sidebar (Still needed for the final LLM text generation step)
load_dotenv()
env_token = os.getenv("HF_TOKEN", "")

st.sidebar.header("🔑 Authentication")
hf_token = st.sidebar.text_input(
    "Hugging Face Token:",
    value=env_token,
    type="password",
    help="Needed only for the final LLM answer generation!"
)

st.sidebar.divider()
st.sidebar.header("⚙️ RAG Settings")
chunk_size = st.sidebar.slider("Chunk Size (characters)", 200, 1500, 600, 100)
chunk_overlap = st.sidebar.slider("Overlap Size", 0, 300, 100, 50)
top_k = st.sidebar.slider("Retrieve Top K Chunks", 1, 5, 3)

st.title("📚 Local Document RAG Q&A System")
st.write("Extracts text and runs semantic math **locally on your computer**, bypassing network limitations.")

# Load local embedding model in cache
@st.cache_resource
def load_local_embedding_model():
    # Downloads a tiny ~90MB model locally once, then runs offline!
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedding_model = load_local_embedding_model()

# 3. Streamlit Session State Initialization
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "filename" not in st.session_state:
    st.session_state.filename = ""

# 4. Helper Functions

def chunk_text(text, size, overlap):
    """Slices long text into smaller overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += (size - overlap)
    return chunks

def cosine_similarity(v1, v2):
    """Computes similarity metrics between query vectors and database vectors."""
    dot_product = np.dot(v1, v2.T)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2, axis=1)
    return dot_product / (norm_v1 * norm_v2)

def generate_text_direct(prompt, token):
    """Generates LLM text using a direct API fallback."""
    API_URL = "https://api-inference.huggingface.co/models/HuggingFaceH4/zephyr-7b-beta"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 300,
            "temperature": 0.2,
            "return_full_text": False
        }
    }
    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "").strip()
            return str(result).strip()
        else:
            return f"Error: Unable to connect to HF Generation API (DNS resolution is down). Code {response.status_code}"
    except Exception as e:
        return f"Local Connection Error: Could not resolve Hugging Face's text server. Check your internet connection."

# 5. File Upload Section
uploaded_file = st.file_uploader("Upload your document (PDF or TXT)", type=["pdf", "txt"])

if uploaded_file and uploaded_file.name != st.session_state.filename:
    st.session_state.filename = uploaded_file.name
    with st.spinner("📄 Reading and processing document..."):
        raw_text = ""
        
        # Read text depending on file extension
        if uploaded_file.name.endswith(".pdf"):
            pdf_reader = PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    raw_text += text + "\n"
        else:
            raw_text = uploaded_file.read().decode("utf-8")
            
        if not raw_text.strip():
            st.error("Could not extract any readable text from the document.")
        else:
            # Chunk the extracted text
            chunks = chunk_text(raw_text, chunk_size, chunk_overlap)
            st.session_state.chunks = chunks
            
            # Embed the text chunks locally (no API call!)
            st.info(f"Generated {len(chunks)} text chunks. Running local vector calculations...")
            embeddings = embedding_model.encode(chunks)
            
            st.session_state.embeddings = np.array(embeddings)
            st.success("✅ Document processed locally. Vector database built!")

# 6. User Query & Generation Interface
if st.session_state.embeddings is not None:
    st.write("---")
    query = st.text_input("Ask a question about your document:")
    
    if query:
        with st.spinner("🔍 Performing local semantic search..."):
            # Embed query locally
            query_vec = embedding_model.encode([query])
            
            # Perform similarity matching locally
            similarities = cosine_similarity(query_vec[0], st.session_state.embeddings)
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            # Gather best matches as context
            retrieved_chunks = [st.session_state.chunks[i] for i in top_indices]
            context = "\n---\n".join(retrieved_chunks)
            
            # Optional: Show search expansion
            with st.expander("🔍 Show Retrieved Document Context"):
                for i, chunk in enumerate(retrieved_chunks):
                    st.write(f"**Chunk {i+1} (Score: {similarities[top_indices[i]]:.4f}):**")
                    st.caption(chunk)
            
            # Show retrieved context local answer assembly
            st.subheader("🤖 Local Context Retrieval Successful!")
            st.write("Your document has been scanned. Below are the closest matching chunks found on your device:")
            for chunk in retrieved_chunks[:2]:
                st.warning(chunk)
                
            # If token is entered and DNS resolves, generate conversational answer
            if hf_token:
                prompt_instruction = (
                    f"Use the provided Document Context to answer the user's question accurately.\n"
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"USER QUESTION: {query}\n\n"
                    f"ANSWER:"
                )
                with st.spinner("💬 Requesting API to draft final summary..."):
                    answer = generate_text_direct(prompt_instruction, hf_token)
                    st.subheader("💡 Synthesized Summary:")
                    st.info(answer)
else:
    st.info("Upload a document to begin the Q&A process.")