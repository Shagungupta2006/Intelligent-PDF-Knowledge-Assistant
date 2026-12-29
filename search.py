from sentence_transformers import SentenceTransformer
import faiss

from pdf_processor import extract_text_from_pdf
from text_chunker import create_chunks
from vector_store import create_embeddings, create_faiss_index


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def search_pdf(question, chunks, index, top_k=3):
    """
    Search the PDF for chunks relevant to the user's question.
    """

    # Convert question into embedding
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    # Search FAISS
    distances, indices = index.search(
        question_embedding.astype("float32"),
        top_k
    )

    results = []

    for distance, index_number in zip(distances[0], indices[0]):

        if index_number < len(chunks):
            results.append({
                "text": chunks[index_number]["text"],
                "page": chunks[index_number]["page"],
                "score": float(distance)
            })

    return results


if __name__ == "__main__":

    # Extract PDF text
    pages = extract_text_from_pdf(r"C:\Users\hp\OneDrive\Desktop\SQL NOTES.docx")

    # Create chunks
    chunks = create_chunks(pages)

    # Create embeddings
    embeddings = create_embeddings(chunks)

    # Create FAISS index
    index = create_faiss_index(embeddings)

    # Ask a question
    question = input("\nAsk a question about the PDF: ")

    results = search_pdf(
        question,
        chunks,
        index,
        top_k=3
    )

    print("\n\n===== SEARCH RESULTS =====")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print(f"Page: {result['page']}")
        print(f"Distance: {result['score']:.4f}")

        print("\nText:")
        print(result["text"][:1000])