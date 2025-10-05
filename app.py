# app.py
import streamlit as st
from PyPDF2 import PdfReader
from PIL import Image
from io import BytesIO
from langchain_core.documents import Document
from rag import PharmaRAG

st.set_page_config(page_title="Pharma KB — RAG", layout="wide", page_icon="💊")
st.title("💊 Pharmaceutical Drug Knowledge Base — Multimodal RAG")

st.markdown("""
Upload drug manuals, research papers, and clinical trial PDFs (text-based).  
Optionally upload molecular structure images (PNG/JPEG) to include molecule embeddings in the knowledge base.
""")

# init rag (cached in Streamlit)
@st.cache_resource
def init_rag():
    # CLIP text/image dim is 512
    return PharmaRAG(embed_dim=512)

rag = init_rag()

# Sidebar: upload PDFs
st.sidebar.header("📁 Upload Documents")
pdf_files = st.sidebar.file_uploader("Upload PDF files (manuals, papers, trials)", type=["pdf"], accept_multiple_files=True)
doc_type = st.sidebar.selectbox("Document type", ["manual", "research_paper", "clinical_trial", "review", "other"])

if st.sidebar.button("Process PDFs"):
    if not pdf_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Processing and indexing PDFs..."):
            for uploaded in pdf_files:
                try:
                    pdf_bytes = uploaded.read()
                    rag.ingest_pdf_bytes(pdf_bytes, source_name=uploaded.name, doc_type=doc_type)
                except Exception as e:
                    st.sidebar.error(f"Failed to process {uploaded.name}: {e}")
        st.sidebar.success("✅ PDFs processed and indexed.")

# Sidebar: optional molecule images
st.sidebar.header("🧪 Upload Molecule Images (optional)")
mol_images = st.sidebar.file_uploader("Upload molecule images (png/jpg)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
if st.sidebar.button("Add Molecule Images"):
    imgs = []
    for f in mol_images or []:
        try:
            img = Image.open(f).convert("RGB")
            imgs.append({"image": img, "name": f.name, "source": f.name, "doc_type": "molecule"})
        except Exception as e:
            st.sidebar.error(f"Failed to read {f.name}: {e}")
    if imgs:
        rag.ingest_structure_images(imgs)
        st.sidebar.success(f"✅ Ingested {len(imgs)} molecule images.")

# Index info
st.sidebar.markdown("---")
st.sidebar.write(f"Indexed items: **{len(rag.vstore)}**")
st.sidebar.write(f"Molecule images stored: **{len(rag.image_store)}**")

# Main app: query
st.header("🔎 Ask about drugs, interactions, or side-effects")
query = st.text_area("Enter your question (e.g., 'Does drug A interact with drug B?')", height=120)

if st.button("Get Explanation"):
    if len(rag.vstore) == 0:
        st.warning("Index is empty. Upload and process PDFs (and optional molecule images) first.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving and generating explanation..."):
            out = rag.query(query.strip())
        st.subheader("📝 Explanation")
        st.write(out["text"])

        if out.get("images"):
            st.subheader("🧬 Relevant Molecule Images")
            cols = st.columns(3)
            for i, img_obj in enumerate(out["images"]):
                name = img_obj.get("name", f"img_{i}")
                img = img_obj.get("image")
                col = cols[i % 3]
                col.image(img, caption=name, use_column_width=True)

st.markdown("""
---
**Notes**
- This app uses CLIP for *both* text and molecule image embeddings so cross-modal retrieval is supported.
- OCR for scanned PDFs is intentionally **not** included (no poppler/pdf2image usage).
- For best results, upload text-based PDFs (searchable PDFs) or provide molecule images separately.
""")
