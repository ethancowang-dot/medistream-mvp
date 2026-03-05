"""Clinical note embedding pipeline.

Chunks clinical notes and stores embeddings in ChromaDB for RAG retrieval.

Usage:
    python -m src.rag.embeddings
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.config import get_settings
from src.llm_provider import get_embeddings
from src.data.models import ClinicalNote, Patient
from src.database import get_session_factory


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create text splitter optimized for clinical notes."""
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )


def get_embedding_function():
    """Get embedding function from the configured provider (Gemini or OpenAI)."""
    return get_embeddings()


def get_vector_store() -> Chroma:
    """Get or create ChromaDB vector store."""
    settings = get_settings()
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embedding_function(),
        persist_directory="data/chroma_db",
    )


def embed_clinical_notes(batch_size: int = 20) -> int:
    """Embed all clinical notes into ChromaDB.

    Args:
        batch_size: Number of notes to process at a time.

    Returns:
        Number of chunks embedded.
    """
    settings = get_settings()
    splitter = get_text_splitter()
    vector_store = get_vector_store()

    SessionFactory = get_session_factory()
    session = SessionFactory()

    try:
        notes = session.query(ClinicalNote).all()
        print(f"📝 Processing {len(notes)} clinical notes...")

        all_texts = []
        all_metadatas = []
        all_ids = []

        for i, note in enumerate(notes):
            # Get patient info for metadata
            patient = (
                session.query(Patient)
                .filter(Patient.synthea_id == note.patient_synthea_id)
                .first()
            )

            # Chunk the clinical note
            chunks = splitter.split_text(note.content)

            for j, chunk in enumerate(chunks):
                doc_id = f"{note.id}_{j}"
                metadata = {
                    "patient_synthea_id": note.patient_synthea_id,
                    "patient_name": f"{patient.first_name} {patient.last_name}" if patient else "Unknown",
                    "note_type": note.note_type,
                    "encounter_id": note.encounter_synthea_id or "",
                    "chunk_index": j,
                    "total_chunks": len(chunks),
                    "source": "clinical_note",
                }

                all_texts.append(chunk)
                all_metadatas.append(metadata)
                all_ids.append(doc_id)

        if all_texts:
            # Batch add to vector store
            for start in range(0, len(all_texts), batch_size):
                end = min(start + batch_size, len(all_texts))
                vector_store.add_texts(
                    texts=all_texts[start:end],
                    metadatas=all_metadatas[start:end],
                    ids=all_ids[start:end],
                )
                print(f"  ✅ Embedded chunks {start+1}-{end} of {len(all_texts)}")

        print(f"\n✅ Embedded {len(all_texts)} chunks from {len(notes)} notes")
        return len(all_texts)

    finally:
        session.close()


def main():
    """Run embedding pipeline."""
    count = embed_clinical_notes()
    print(f"Total chunks: {count}")


if __name__ == "__main__":
    main()
