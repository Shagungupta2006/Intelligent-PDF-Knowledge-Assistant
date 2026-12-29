
import streamlit as st
import numpy as np
import faiss
import torch

from functools import lru_cache
from sentence_transformers import SentenceTransformer

# Limit CPU usage for an 8 GB RAM, CPU-only computer.
torch.set_num_threads(2)


@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )


@st.cache_data(show_spinner=False)
def encode_texts(texts):
    model = load_embedding_model()

    embeddings = model.encode(
        list(texts),
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings, dtype="float32")


def create_embeddings(chunks):
    texts = tuple(
        chunk.get("text", "").strip()
        for chunk in chunks
        if chunk.get("text", "").strip()
    )

    if not texts:
        raise ValueError("No readable text was found.")

    return encode_texts(texts)


def embed_query(question):
    model = load_embedding_model()

    embedding = model.encode(
        [question],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embedding, dtype="float32")


def create_faiss_index(embeddings):
    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Invalid or empty embeddings.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index
