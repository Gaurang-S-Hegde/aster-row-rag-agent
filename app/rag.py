from pathlib import Path
import re

import faiss
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. KNOWLEDGE BASE LOCATION
# =========================================================

KNOWLEDGE_BASE_DIR = (
    Path(__file__).resolve().parent.parent / "knowledge-base"
)


# =========================================================
# 2. EMBEDDING MODEL
# =========================================================

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)


# =========================================================
# 3. EXTRACT DOCUMENT METADATA
# =========================================================

def extract_metadata(content: str) -> dict:
    """
    Extract metadata from the beginning of a
    knowledge-base document.
    """

    metadata = {
        "status": None,
        "effective_date": None,
        "last_reviewed": None,
        "policy_authority": None,
        "supersedes": None,
        "superseded_by": None,
        "audience": None,
        "customer_answering": None,
    }

    patterns = {
        "status": r"status:\s*(.+)",
        "effective_date": r"effective_date:\s*(.+)",
        "last_reviewed": r"last_reviewed:\s*(.+)",
        "policy_authority": r"policy_authority:\s*(.+)",
        "supersedes": r"supersedes:\s*(.+)",
        "superseded_by": r"superseded_by:\s*(.+)",
        "audience": r"audience:\s*(.+)",
        "customer_answering": r"customer_answering:\s*(.+)",
    }

    for key, pattern in patterns.items():

        match = re.search(
            pattern,
            content,
            re.IGNORECASE,
        )

        if match:
            metadata[key] = match.group(1).strip()

    return metadata


# =========================================================
# 4. LOAD DOCUMENTS
# =========================================================

def load_documents() -> list:
    """
    Load all Markdown documents from the knowledge base.
    """

    documents = []

    for file_path in sorted(
        KNOWLEDGE_BASE_DIR.glob("*.md")
    ):

        content = file_path.read_text(
            encoding="utf-8"
        )

        metadata = extract_metadata(
            content
        )

        documents.append(
            {
                "filename": file_path.name,
                "content": content,
                "metadata": metadata,
            }
        )

    return documents


# =========================================================
# 5. SPLIT DOCUMENT INTO READABLE CHUNKS
# =========================================================

def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list:
    """
    Split a document into readable overlapping chunks.

    Paragraph boundaries are preferred so that chunks
    do not unnecessarily start in the middle of sentences.
    """

    if not text or not text.strip():
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(
            r"\n\s*\n",
            text,
        )
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # If the paragraph fits in the current chunk,
        # add it.
        if (
            not current_chunk
            or len(current_chunk)
            + len(paragraph)
            + 2
            <= chunk_size
        ):

            if current_chunk:
                current_chunk += "\n\n"

            current_chunk += paragraph

        else:

            # Save the current chunk.
            chunks.append(
                current_chunk.strip()
            )

            # Create overlap from the previous chunk.
            overlap_text = current_chunk[
                -overlap:
            ].strip()

            current_chunk = (
                overlap_text
                + "\n\n"
                + paragraph
            )

    # Add final chunk.
    if current_chunk.strip():
        chunks.append(
            current_chunk.strip()
        )

    return chunks


# =========================================================
# 6. CREATE CHUNKS FOR ALL DOCUMENTS
# =========================================================

def create_chunks(documents: list) -> list:
    """
    Convert documents into searchable chunks.

    Each chunk keeps:
    - chunk_id
    - filename
    - content
    - metadata
    """

    all_chunks = []

    for document in documents:

        chunks = chunk_text(
            document["content"]
        )

        for index, chunk in enumerate(
            chunks
        ):

            all_chunks.append(
                {
                    "chunk_id": (
                        f"{document['filename']}_{index}"
                    ),
                    "filename": document["filename"],
                    "content": chunk,
                    "metadata": document["metadata"],
                }
            )

    return all_chunks


# =========================================================
# 7. BUILD FAISS VECTOR INDEX
# =========================================================

def build_vector_index(chunks: list):
    """
    Create embeddings for all chunks
    and store them in a FAISS index.
    """

    if not chunks:
        raise ValueError(
            "No chunks were provided."
        )

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(embeddings)

    return index, embeddings


# =========================================================
# 8. SEARCH VECTOR INDEX
# =========================================================

def search_chunks(
    query: str,
    chunks: list,
    index,
    top_k: int = 5,
) -> list:
    """
    Search the FAISS index and rerank the retrieved chunks.

    Retrieval uses semantic similarity first, then the existing
    authority and keyword reranking logic. A larger candidate pool
    is used so that relevant documents such as current and legacy
    policy versions are not lost before reranking.
    """

    if not query or not query.strip():
        return []

    if not chunks:
        return []

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Retrieve a larger candidate pool before reranking.
    # This is important because authority/keyword ranking happens
    # after semantic retrieval.
    candidate_k = min(
        max(top_k * 4, 20),
        len(chunks),
    )

    scores, indices = index.search(
        query_embedding,
        candidate_k,
    )

    results = []
    seen_chunk_ids = set()

    for score, index_position in zip(
        scores[0],
        indices[0],
    ):
        if index_position < 0:
            continue

        chunk = chunks[int(index_position)].copy()

        chunk_id = chunk.get("chunk_id")

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)
        chunk["score"] = float(score)
        results.append(chunk)

    # Also add chunks with strong lexical matches. This helps exact
    # entities such as TrailPlus, Canada, Germany, warranty, and
    # Breeze Tumbler when the embedding rank is not high enough.
    query_words = set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            query.lower(),
        )
    )

    stop_words = {
        "the", "a", "an", "is", "are", "was", "were",
        "do", "does", "did", "i", "me", "my", "you",
        "your", "we", "our", "what", "when", "where",
        "how", "can", "could", "would", "should", "to",
        "for", "of", "and", "or", "in", "on", "with",
        "about", "it", "this", "that",
    }

    query_words -= stop_words

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")

        if chunk_id in seen_chunk_ids:
            continue

        filename = str(
            chunk.get("filename", "")
        ).lower()

        content = str(
            chunk.get("content", "")
        ).lower()

        searchable_text = (
            filename + " " + content
        )

        matches = sum(
            1
            for word in query_words
            if word in searchable_text
        )

        # Add only meaningful lexical matches. Keeping this threshold
        # low allows exact policy/product/country names to be recovered.
        if matches > 0:
            candidate = chunk.copy()
            candidate["score"] = 0.0
            candidate["keyword_candidate_score"] = matches
            results.append(candidate)
            seen_chunk_ids.add(chunk_id)

    # Existing reranking knows about semantic similarity, source
    # authority, filenames, and return-policy preference.
    return rerank_results(
        results,
        query,
    )


# =========================================================
# 9. SOURCE AUTHORITY SCORE
# =========================================================

def authority_score(chunk: dict) -> int:
    """
    Score a source based on how authoritative it is.

    Higher score = more suitable for customer answers.
    """

    metadata = chunk.get(
        "metadata",
        {},
    )

    status = str(
        metadata.get("status") or ""
    ).lower()

    authority = str(
        metadata.get("policy_authority") or ""
    ).lower()

    customer_answering = str(
        metadata.get("customer_answering") or ""
    ).lower()

    score = 0

    # Official source.
    if authority == "official":
        score += 30

    # Current/active source.
    if status == "active":
        score += 30

    # Old source.
    if status == "superseded":
        score -= 40

    # Draft source.
    if status == "draft":
        score -= 50

    # Not intended for customer answers.
    if customer_answering == "false":
        score -= 50

    return score


# =========================================================
# 10. RERANK RESULTS
# =========================================================

def rerank_results(
    results: list,
    query: str = "",
) -> list:
    """
    Rerank retrieved chunks using:

    1. Semantic similarity
    2. Source authority
    3. Keyword relevance

    This helps a general return question prefer the
    main current returns policy over a specialized
    damaged/wrong-items document.
    """

    query_words = set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            query.lower(),
        )
    )

    # Treat return and returns as related.
    if "return" in query_words:
        query_words.add("returns")

    if "returns" in query_words:
        query_words.add("return")

    for result in results:

        semantic_score = result.get(
            "score",
            0.0,
        )

        source_score = authority_score(
            result
        )

        filename = str(
            result.get(
                "filename",
                "",
            )
        ).lower()

        content = str(
            result.get(
                "content",
                "",
            )
        ).lower()

        # -------------------------------------------------
        # Words in filename
        # -------------------------------------------------

        filename_words = set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                filename,
            )
        )

        # -------------------------------------------------
        # Words in content
        # -------------------------------------------------

        content_words = set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                content,
            )
        )

        filename_matches = (
            query_words & filename_words
        )

        content_matches = (
            query_words & content_words
        )

        # Filename matches are given stronger weight
        # because filenames often describe the document.
        keyword_score = (
            len(filename_matches) * 15
            + len(content_matches) * 2
        )

        # -------------------------------------------------
        # General returns-policy boost
        # -------------------------------------------------

        if (
            "return" in query_words
            or "returns" in query_words
        ):

            if (
                "returns-policy-current"
                in filename
            ):
                keyword_score += 25

        # -------------------------------------------------
        # Store scores
        # -------------------------------------------------

        result["authority_score"] = (
            source_score
        )

        result["keyword_score"] = (
            keyword_score
        )

        result["combined_score"] = (
            semantic_score * 100
            + source_score
            + keyword_score
        )

    # Highest combined score first.
    results.sort(
        key=lambda item: item[
            "combined_score"
        ],
        reverse=True,
    )

    return results


# =========================================================
# 11. CUSTOMER SAFETY CHECK
# =========================================================

def is_customer_safe(chunk: dict) -> bool:
    """
    Determine whether a retrieved chunk is suitable
    for customer-facing answers.
    """

    metadata = chunk.get(
        "metadata",
        {},
    )

    status = str(
        metadata.get("status") or ""
    ).lower()

    authority = str(
        metadata.get("policy_authority") or ""
    ).lower()

    customer_answering = str(
        metadata.get(
            "customer_answering"
        ) or ""
    ).lower()

    # Drafts are not customer-facing.
    if status == "draft":
        return False

    # Superseded documents are not current policy.
    if status == "superseded":
        return False

    # Only official sources are authoritative.
    if authority != "official":
        return False

    # Explicitly internal/non-customer content.
    if customer_answering == "false":
        return False

    return True


# =========================================================
# 12. DETECT POLICY CONFLICTS
# =========================================================

def detect_conflict(results: list) -> bool:
    """
    Detect potentially conflicting policy versions.

    A conflict may exist when:
    - multiple active sources are retrieved, or
    - an active and superseded source are retrieved.
    """

    if len(results) < 2:
        return False

    active_sources = []
    superseded_sources = []

    for result in results:

        metadata = result.get(
            "metadata",
            {},
        )

        status = str(
            metadata.get("status") or ""
        ).lower()

        if status == "active":
            active_sources.append(result)

        elif status == "superseded":
            superseded_sources.append(result)

    # Multiple active sources may disagree.
    if len(active_sources) > 1:
        return True

    # Current + old policy were both retrieved.
    if (
        active_sources
        and superseded_sources
    ):
        return True

    return False