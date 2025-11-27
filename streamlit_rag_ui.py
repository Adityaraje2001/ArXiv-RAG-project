# streamlit_rag_ui.py
# Streamlit app: upload ArXiv PDFs, index into Chroma, and get summaries (Gemini or extractive fallback)
# Run: .\venv\Scripts\Activate.ps1  then: streamlit run streamlit_rag_ui.py
# Requirements: streamlit, sentence-transformers, chromadb, PyMuPDF, google-genai (optional)

import os
from pathlib import Path
import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
import fitz
import tempfile
import traceback

import streamlit as st
st.set_page_config(page_title="ArXiv RAG UI", layout="wide")
st.title("ArXiv RAG — Loading (safe mode)")

# Show a visible note while we do backend initialization
st.write("Initializing backend components (embedding model, Chroma). This can take 30s–2m on first run while weights download.")
status_box = st.empty()

# Lazy/cached loader for heavy resources
@st.cache_resource(show_spinner=False)
def init_backend(chroma_dir: str, embed_model_name: str):
    """
    Initialize and return (embedder, chroma_client, persistent_flag, error).
    If error occurs, returns (None, None, False, error_str).
    """
    try:
        # Do imports inside function to avoid blocking top-level import
        from sentence_transformers import SentenceTransformer
        import chromadb
        try:
            from chromadb.config import Settings
        except Exception:
            Settings = None
        # initialize embedder
        embedder = SentenceTransformer(embed_model_name)

        # flexible chroma client helper (small local variant)
        def get_chroma_client(persist_dir):
            # attempt a few constructors
            try:
                if Settings is not None:
                    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_dir))
                    return client, True
            except Exception:
                pass
            try:
                PersistentClient = getattr(chromadb, "PersistentClient", None)
                if PersistentClient:
                    try:
                        client = PersistentClient(persist_dir)
                        return client, True
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                client = chromadb.Client(persist_directory=persist_dir)
                return client, True
            except Exception:
                pass
            # fallback
            client = chromadb.Client()
            return client, False

        client, persistent = get_chroma_client(chroma_dir)
        return embedder, client, persistent, None
    except Exception as e:
        import traceback as _tb
        return None, None, False, _tb.format_exc()

# Provide visible spinner and get result
with st.spinner("Loading embedder and Chroma (this will only happen once)..."):
    EMBED_MODEL = "all-MiniLM-L6-v2"
    CHROMA_DIR = str((st.session_state.get("project_root") or ".") + "/data/chroma_db")
    embedder, chroma_client, chroma_persistent, backend_error = init_backend(CHROMA_DIR, EMBED_MODEL)

if backend_error:
    status_box.error("Backend initialization failed — see details below.")
    st.code(backend_error)
    st.stop()
else:
    status_box.success("Backend initialized successfully — you can use the app now.")



# try to import genai (Gemini SDK)
try:
    from google import genai
except Exception:
    genai = None

# ----------------- Helper: flexible chroma client -----------------
def get_chroma_client(persist_dir: str):
    """Try multiple constructors for chroma across versions."""
    try:
        from chromadb.config import Settings
    except Exception:
        Settings = None
    # attempt legacy Settings
    try:
        if Settings is not None:
            client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_dir))
            return client, True
    except Exception:
        pass
    # attempt PersistentClient
    try:
        PersistentClient = getattr(chromadb, "PersistentClient", None)
        if PersistentClient is not None:
            for kw in ("persist_directory","path","persist_path","directory"):
                try:
                    client = PersistentClient(**{kw: persist_dir})
                    return client, True
                except Exception:
                    pass
            try:
                client = PersistentClient(persist_dir)
                return client, True
            except Exception:
                pass
    except Exception:
        pass
    # attempt Client(persist_directory=...)
    try:
        client = chromadb.Client(persist_directory=persist_dir)
        return client, True
    except Exception:
        pass
    # fallback
    client = chromadb.Client()
    return client, False

# ----------------- Config -----------------
ROOT = Path.cwd()
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
TEXT_DIR = DATA_DIR / "texts"
CHROMA_DIR = str(DATA_DIR / "chroma_db")

for d in (PDF_DIR, TEXT_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "arxiv_papers"

# load embedder
@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)

embedder = load_embedder()
client, persistent = get_chroma_client(CHROMA_DIR)
st.sidebar.write("Chroma persistence:", "Yes" if persistent else "No")

# ensure collection
existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME not in existing:
    client.create_collection(COLLECTION_NAME)
collection = client.get_collection(COLLECTION_NAME)

# ----------------- PDF utilities -----------------
def pdf_to_text_stream(pdf_path: Path) -> str:
    text = []
    try:
        with fitz.open(str(pdf_path)) as doc:
            for p in doc:
                text.append(p.get_text("text") or "")
    except Exception:
        return ""
    return "\n\n".join(text)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200):
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

# ----------------- Gemini helper -----------------
def init_gemini_client():
    key = os.getenv("GEMINI_API_KEY")
    if genai is None or not key:
        return None
    try:
        try:
            c = genai.Client(api_key=key)
            return c
        except Exception:
            if hasattr(genai, "configure"):
                genai.configure(api_key=key)
                return genai.Client()
    except Exception:
        return None

gemini_client = init_gemini_client()

# ----------------- UI -----------------
st.title("ArXiv RAG — Upload papers & get summaries")

with st.sidebar:
    st.header("Actions")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"]) 
    if st.button("Index uploaded PDF"):
        if not uploaded:
            st.warning("Choose a PDF first.")
        else:
            # save uploaded
            out_path = PDF_DIR / uploaded.name
            with open(out_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.success(f"Saved: {out_path.name}")
            st.info("Extracting & indexing — this may take a minute...")
            try:
                text = pdf_to_text_stream(out_path)
                txt_path = TEXT_DIR / (out_path.stem + ".txt")
                txt_path.write_text(text, encoding="utf-8")
                chunks = chunk_text(text)
                # embed and add in small batches
                batch = []
                ids = []
                metas = []
                for i, ch in enumerate(chunks):
                    ids.append(f"{out_path.stem}_chunk_{i}")
                    batch.append(ch)
                    metas.append({"source": out_path.name})
                    if len(batch) >= 8:
                        embs = embedder.encode(batch, convert_to_numpy=True, show_progress_bar=False)
                        client.get_collection(COLLECTION_NAME).add(documents=batch, metadatas=metas, ids=ids, embeddings=[e.tolist() for e in embs])
                        batch = []
                        ids = []
                        metas = []
                if batch:
                    embs = embedder.encode(batch, convert_to_numpy=True, show_progress_bar=False)
                    client.get_collection(COLLECTION_NAME).add(documents=batch, metadatas=metas, ids=ids, embeddings=[e.tolist() for e in embs])
                if persistent:
                    try:
                        client.persist()
                    except Exception:
                        pass
                st.success("Indexing complete.")
            except Exception as e:
                st.error("Indexing failed: " + str(e))
                st.text(traceback.format_exc())

    st.markdown("---")
    st.write("Gemini: ")
    st.write("ENABLED" if gemini_client else "DISABLED")

# main area — list uploaded papers
st.header("Indexed papers")
pdfs = sorted(PDF_DIR.glob("*.pdf"))
if not pdfs:
    st.info("No PDFs in data/pdfs. Upload one from the sidebar.")
else:
    choices = [p.name for p in pdfs]
    sel = st.selectbox("Choose a paper:", choices)
    if sel:
        paper_path = PDF_DIR / sel
        st.subheader(sel)
        if st.button("Open raw PDF"):
            st.write(f"PDF path: {paper_path}")
        # show quick preview of extracted text
        txt_file = TEXT_DIR / (paper_path.stem + ".txt")
        if txt_file.exists():
            preview = txt_file.read_text(encoding="utf-8")[:2000]
            st.text_area("Preview (first 2000 chars)", preview, height=200)
        else:
            st.info("No extracted text file found for this paper.")

        # Summarize options
        st.subheader("Get summary")
        topk = st.slider("How many chunks to retrieve for summary", min_value=3, max_value=30, value=12)
        summary_style = st.selectbox("Summary method", ["Gemini (if available)", "Extractive (top chunks)"])
        if st.button("Get Summary"):
            st.info("Retrieving top chunks...")
            # build query embedding and retrieve topk overall for this source
            q_emb = embedder.encode(["summarize this paper"])[0].tolist()
            try:
                res = client.get_collection(COLLECTION_NAME).query(query_embeddings=[q_emb], n_results=topk, include=["documents","metadatas","distances"])
                docs = res['documents'][0]
                metas = res['metadatas'][0]
                dists = res['distances'][0]
            except Exception as e:
                st.error("Retrieval failed: " + str(e))
                docs, metas, dists = [], [], []

            # filter by this paper
            filtered = [d for d,m in zip(docs,metas) if m.get('source') == sel]
            if not filtered:
                st.warning("No indexed chunks found for this paper — maybe re-index it.")
            else:
                context = "\n\n---\n\n".join(filtered)
                if summary_style.startswith("Gemini") and gemini_client:
                    st.info("Calling Gemini for abstractive summary...")
                    prompt = f"Summarize the following paper in 5 concise bullet points. Use only the context.\n\nContext:\n{context}\n\nBulleted summary:" 
                    try:
                        try:
                            resp = gemini_client.models.generate_content(model="gemini-2.5-flash", contents=prompt, max_output_tokens=512)
                            out = getattr(resp, 'text', None) or str(resp)
                        except Exception:
                            resp = gemini_client.generate_text(model="gemini-2.5-flash", prompt=prompt, max_output_tokens=512)
                            out = getattr(resp, 'text', None) or str(resp)
                        st.success("Summary (Gemini):")
                        st.write(out)
                    except Exception as e:
                        st.error("Gemini call failed: " + str(e))
                        st.text(traceback.format_exc())
                else:
                    st.info("Showing top chunks as extractive summary:")
                    for i,ch in enumerate(filtered[:8]):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.write(ch[:800])

# footer
st.markdown("---")
st.caption("Built with Streamlit — upload a PDF, click 'Index uploaded PDF', then select and get summary.")
