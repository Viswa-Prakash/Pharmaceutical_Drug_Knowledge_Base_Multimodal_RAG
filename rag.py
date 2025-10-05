# rag.py
import os
import io
import numpy as np
import torch
from PIL import Image
from dotenv import load_dotenv

from transformers import CLIPProcessor, CLIPModel
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain.schema.messages import HumanMessage

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

import faiss

# -----------------------------
# Environment
# -----------------------------
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# CLIP (single model for text + images)
# -----------------------------
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

# -----------------------------
# Embedding helpers (CLIP)
# -----------------------------
@torch.no_grad()
def embed_text_clip(text: str) -> np.ndarray:
    """Embed text using CLIP text encoder; return normalized numpy vector (float32)."""
    if text is None:
        text = ""
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77)
    for k, v in inputs.items():
        inputs[k] = v.to(device)
    feats = clip_model.get_text_features(**inputs)  # (1, D)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    vec = feats.cpu().numpy()[0].astype(np.float32)
    return vec


@torch.no_grad()
def embed_image_clip(image: Image.Image) -> np.ndarray:
    """Embed PIL image using CLIP image encoder; return normalized numpy vector (float32)."""
    inputs = clip_processor(images=[image], return_tensors="pt")
    for k, v in inputs.items():
        inputs[k] = v.to(device)
    feats = clip_model.get_image_features(**inputs)  # (1, D)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    vec = feats.cpu().numpy()[0].astype(np.float32)
    return vec


# -----------------------------
# Simple FAISS-backed VectorStore (single index for both text & images)
# -----------------------------
class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # inner product on normalized vectors == cosine
        self.docs = []       # list[Document]
        self.metadatas = []  # list[dict]

    def add(self, emb: np.ndarray, doc: Document):
        emb = np.asarray(emb, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        self.index.add(emb)
        self.docs.append(doc)
        self.metadatas.append(doc.metadata or {})

    def search(self, query_emb: np.ndarray, k: int = 5):
        q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        D, I = self.index.search(q, min(k, len(self.docs)))
        results = []
        for idx in I[0]:
            if idx == -1:
                continue
            results.append(self.docs[idx])
        return results

    def __len__(self):
        return len(self.docs)


# -----------------------------
# Multimodal RAG for Pharmaceutical KB
# -----------------------------
class PharmaRAG:
    def __init__(self, embed_dim: int = 512):
        # CLIP vit base patch32 has dimension 512
        self.embed_dim = embed_dim
        self.vstore = VectorStore(dimension=embed_dim)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
        self.llm = init_chat_model("openai:gpt-4.1")
        self.checkpointer = MemorySaver()
        self.image_store = {}   # {image_name: PIL.Image}
        self.graph = self._create_graph()

    # -------------------------
    # Ingest PDF text (no OCR)
    # -------------------------
    def ingest_pdf_bytes(self, pdf_bytes: bytes, source_name: str, doc_type: str = "manual"):
        """
        Extract text with PyPDF2 and index chunks with CLIP text embeddings.
        doc_type examples: "manual", "research_paper", "clinical_trial"
        """
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        page_docs = []
        for i, page in enumerate(reader.pages):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt and txt.strip():
                page_docs.append(Document(page_content=txt, metadata={"source": source_name, "page": i, "doc_type": doc_type}))

        # chunk & embed
        if page_docs:
            for doc in page_docs:
                chunks = self.splitter.split_documents([doc])
                for chunk in chunks:
                    emb = embed_text_clip(chunk.page_content or "")
                    md = dict(chunk.metadata or {})
                    md.setdefault("type", "text")
                    doc_for_store = Document(page_content=chunk.page_content, metadata=md)
                    self.vstore.add(emb, doc_for_store)

    # -------------------------
    # Optional: ingest molecule images uploaded separately (PNG, SVG->converted)
    # -------------------------
    def ingest_structure_images(self, images: list):
        """
        images: list of {"image": PIL.Image, "name": str, "source": str (optional, e.g., 'pubchem'), "doc_type": 'molecule' }
        Stores the image and its CLIP image embedding in the same FAISS index as text.
        """
        for img_data in images:
            img = img_data["image"]
            name = img_data.get("name", f"molecule_{len(self.image_store)+1}")
            emb = embed_image_clip(img)
            md = {
                "source": img_data.get("source", name),
                "page": None,
                "doc_type": img_data.get("doc_type", "molecule_image"),
                "type": "image",
            }
            self.image_store[name] = img.copy()
            doc = Document(page_content=f"Image: {name}", metadata=md)
            self.vstore.add(emb, doc)

    # -------------------------
    # LangGraph workflow:
    #  retrieve_drug_info -> retrieve_clinical_trials -> generate_explanation
    # -------------------------
    def _create_graph(self):
        workflow = StateGraph(dict)

        def retrieve_drug_info(state):
            q_text = state.get("query_text", "")
            if not q_text:
                return {"query_text": q_text, "drug_hits": [], "trial_hits": []}
            q_emb = embed_text_clip(q_text)
            hits = self.vstore.search(q_emb, k=12)
            # drug info = docs where doc_type in manual/research_paper
            drug_hits = [d for d in hits if (d.metadata or {}).get("doc_type") in ["manual", "research_paper", "drug_info", "review"]]
            return {"query_text": q_text, "drug_hits": drug_hits, "trial_hits": []}

        def retrieve_clinical_trials(state):
            q_text = state.get("query_text", "")
            # try retrieving docs specifically marked as clinical_trial first
            q_emb = embed_text_clip(q_text + " clinical trial results")
            hits = self.vstore.search(q_emb, k=12)
            trial_hits = [d for d in hits if (d.metadata or {}).get("doc_type") in ["clinical_trial", "trial", "rct"]]
            # keep previously retrieved drug_hits as well
            return {"query_text": q_text, "drug_hits": state.get("drug_hits", []), "trial_hits": trial_hits}

        def generate_explanation(state):
            q_text = state.get("query_text", "")
            drug_hits = state.get("drug_hits", []) or []
            trial_hits = state.get("trial_hits", []) or []

            parts = [{"type": "text", "text": f"User question: {q_text}\n\n"}]

            if drug_hits:
                drug_context = "\n\n".join([f"[Source:{h.metadata.get('source','')}] {h.page_content[:800]}" for h in drug_hits[:5]])
                parts.append({"type": "text", "text": "Drug information (manuals / reviews):\n" + drug_context + "\n\n"})

            if trial_hits:
                trial_context = "\n\n".join([f"[Source:{h.metadata.get('source','')}] {h.page_content[:800]}" for h in trial_hits[:5]])
                parts.append({"type": "text", "text": "Clinical trial excerpts:\n" + trial_context + "\n\n"})

            # Mention any retrieved molecule images by name (if applicable)
            # Find image docs in combined results (in vstore, type == 'image')
            image_docs = [d for d in (drug_hits + trial_hits) if (d.metadata or {}).get("type") == "image"]
            if image_docs:
                image_names = ", ".join(d.metadata.get("source") for d in image_docs[:6])
                parts.append({"type": "text", "text": f"Relevant molecular images: {image_names}\n\n"})

            parts.append({"type": "text", "text": "Please provide a clear, concise explanation about interactions, known side-effects, and citations to the sources above. If evidence conflicts, explain differences and reference sources."})

            message = HumanMessage(content=parts)
            try:
                response = self.llm.invoke([message])
            except Exception as e:
                return {"answer": {"text": f"LLM invocation failed: {e}", "images": []}}

            answer_text = getattr(response, "content", None)
            if answer_text is None:
                answer_text = str(response)

            # collect image objects for display if any
            images_out = []
            for d in (drug_hits + trial_hits):
                md = d.metadata or {}
                if md.get("type") == "image":
                    src = md.get("source")
                    if src and src in self.image_store:
                        images_out.append({"name": src, "image": self.image_store[src]})

            return {"answer": {"text": answer_text, "images": images_out}}

        workflow.add_node("retrieve_drug_info", retrieve_drug_info)
        workflow.add_node("retrieve_clinical_trials", retrieve_clinical_trials)
        workflow.add_node("generate_explanation", generate_explanation)

        workflow.set_entry_point("retrieve_drug_info")
        workflow.add_edge("retrieve_drug_info", "retrieve_clinical_trials")
        workflow.add_edge("retrieve_clinical_trials", "generate_explanation")
        workflow.add_edge("generate_explanation", END)

        return workflow.compile(checkpointer=self.checkpointer)

    # -------------------------
    # Query
    # -------------------------
    def query(self, query_text: str):
        if not query_text or not query_text.strip():
            return {"text": "Please provide a question.", "images": []}
        state = {"query_text": query_text}
        res = self.graph.invoke(state, config={"configurable": {"thread_id": "streamlit-session"}})
        ans = res.get("answer") if isinstance(res, dict) else res
        if not ans:
            return {"text": "No answer found.", "images": []}
        return {"text": ans.get("text", ""), "images": ans.get("images", [])}
