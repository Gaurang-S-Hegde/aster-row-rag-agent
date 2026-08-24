from app.rag import (
    load_documents,
    create_chunks,
    build_vector_index,
    search_chunks,
    authority_score,
    is_customer_safe,
    detect_conflict,
)


# =========================================================
# 1. DOCUMENT LOADING TESTS
# =========================================================

def test_load_all_knowledge_base_documents():
    documents = load_documents()

    assert len(documents) == 14


def test_documents_have_required_fields():
    documents = load_documents()

    for document in documents:
        assert "filename" in document
        assert "content" in document
        assert "metadata" in document


def test_returns_policy_is_loaded():
    documents = load_documents()

    filenames = [
        document["filename"]
        for document in documents
    ]

    assert "01-returns-policy-current.md" in filenames


def test_legacy_returns_policy_is_loaded():
    documents = load_documents()

    filenames = [
        document["filename"]
        for document in documents
    ]

    assert "02-returns-policy-legacy.md" in filenames


def test_metadata_is_extracted():
    documents = load_documents()

    current_policy = next(
        document
        for document in documents
        if document["filename"]
        == "01-returns-policy-current.md"
    )

    metadata = current_policy["metadata"]

    assert metadata["status"] is not None
    assert metadata["effective_date"] is not None
    assert metadata["policy_authority"] is not None


# =========================================================
# 2. CHUNKING TESTS
# =========================================================

def test_documents_are_split_into_chunks():
    documents = load_documents()

    chunks = create_chunks(documents)

    assert len(chunks) > len(documents)


def test_chunks_have_required_fields():
    documents = load_documents()

    chunks = create_chunks(documents)

    for chunk in chunks:
        assert "chunk_id" in chunk
        assert "filename" in chunk
        assert "content" in chunk
        assert "metadata" in chunk


def test_chunk_keeps_source_filename():
    documents = load_documents()

    chunks = create_chunks(documents)

    return_chunks = [
        chunk
        for chunk in chunks
        if chunk["filename"]
        == "01-returns-policy-current.md"
    ]

    assert len(return_chunks) > 0


def test_chunk_keeps_metadata():
    documents = load_documents()

    chunks = create_chunks(documents)

    current_chunks = [
        chunk
        for chunk in chunks
        if chunk["filename"]
        == "01-returns-policy-current.md"
    ]

    assert len(current_chunks) > 0

    metadata = current_chunks[0]["metadata"]

    assert metadata["status"] is not None
    assert metadata["policy_authority"] is not None


# =========================================================
# 3. VECTOR SEARCH TEST
# =========================================================

def test_vector_search_returns_relevant_chunks():
    documents = load_documents()

    chunks = create_chunks(documents)

    index, _ = build_vector_index(chunks)

    results = search_chunks(
        "How many days does a regular customer have to return an item?",
        chunks,
        index,
        top_k=5,
    )

    assert len(results) > 0

    filenames = [
        result["filename"]
        for result in results
    ]

    assert "01-returns-policy-current.md" in filenames


# =========================================================
# 4. AUTHORITY SCORE TESTS
# =========================================================

def test_active_official_policy_gets_high_authority_score():
    documents = load_documents()

    current_policy = next(
        document
        for document in documents
        if document["filename"]
        == "01-returns-policy-current.md"
    )

    score = authority_score(current_policy)

    assert score > 0


def test_legacy_policy_is_lower_priority():
    documents = load_documents()

    legacy_policy = next(
        document
        for document in documents
        if document["filename"]
        == "02-returns-policy-legacy.md"
    )

    score = authority_score(legacy_policy)

    assert score < 0


def test_internal_draft_is_not_customer_authority():
    documents = load_documents()

    internal_document = next(
        document
        for document in documents
        if document["filename"]
        == "14-internal-content-migration-notes.md"
    )

    score = authority_score(internal_document)

    assert score < 0


# =========================================================
# 5. POLICY RANKING TEST
# =========================================================

def test_current_returns_policy_ranks_above_legacy_policy():
    documents = load_documents()

    chunks = create_chunks(documents)

    index, _ = build_vector_index(chunks)

    results = search_chunks(
        "What is the return window?",
        chunks,
        index,
        top_k=10,
    )

    filenames = [
        result["filename"]
        for result in results
    ]

    assert "01-returns-policy-current.md" in filenames
    assert "02-returns-policy-legacy.md" in filenames

    current_position = filenames.index(
        "01-returns-policy-current.md"
    )

    legacy_position = filenames.index(
        "02-returns-policy-legacy.md"
    )

    assert current_position < legacy_position


# =========================================================
# 6. CUSTOMER SAFETY TEST
# =========================================================

def test_internal_document_is_not_customer_safe():
    documents = load_documents()

    internal_document = next(
        document
        for document in documents
        if document["filename"]
        == "14-internal-content-migration-notes.md"
    )

    assert is_customer_safe(
        internal_document
    ) is False


# =========================================================
# 7. CONFLICT DETECTION TESTS
# =========================================================

def test_detect_conflict_when_active_and_superseded_sources_exist():
    results = [
        {
            "filename": "01-returns-policy-current.md",
            "metadata": {
                "status": "active",
                "policy_authority": "official",
            },
        },
        {
            "filename": "02-returns-policy-legacy.md",
            "metadata": {
                "status": "superseded",
                "policy_authority": "official",
            },
        },
    ]

    assert detect_conflict(results) is True


def test_no_conflict_with_only_active_source():
    results = [
        {
            "filename": "01-returns-policy-current.md",
            "metadata": {
                "status": "active",
                "policy_authority": "official",
            },
        }
    ]

    assert detect_conflict(results) is False


def test_no_conflict_with_empty_results():
    assert detect_conflict([]) is False