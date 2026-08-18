import os
import tempfile
import fitz
from app.utils.pdf_utils import extract_text_from_pdf
from app.services.rag import chunk_text, index_documents


def create_pdf(path: str, pages_text: list):
    doc = fitz.open()
    for t in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), t)
    doc.save(path)
    doc.close()


def test_pdf_text_extraction_and_chunking(tmp_path, monkeypatch):
    p = tmp_path / "test.pdf"
    create_pdf(str(p), ["This is page one. It contains some text.", "Second page with more content."])

    pages = extract_text_from_pdf(str(p))
    assert len(pages) == 2
    assert "This is page one" in pages[0]

    chunks = chunk_text(pages[0], chunk_size=20, overlap=5)
    assert len(chunks) >= 1
    for c in chunks:
        assert isinstance(c, str) and c.strip()


def test_index_documents_preserves_metadata_and_handles_empty(tmp_path, monkeypatch):
    # Create one normal PDF and one empty PDF
    good = tmp_path / "good.pdf"
    empty = tmp_path / "empty.pdf"
    create_pdf(str(good), ["Important findings on dataset X."])
    create_pdf(str(empty), [""])  # page with no text

    captured = {"calls": []}

    def fake_get_collection(name):
        return object()

    def fake_add_vectors(collection, ids, documents, metadatas, embeddings):
        # capture the metadatas for assertions
        captured["calls"].append({"ids": ids, "documents": documents, "metadatas": metadatas, "embeddings": embeddings})

    monkeypatch.setattr('app.services.vectorstore.get_or_create_collection', fake_get_collection)
    monkeypatch.setattr('app.services.vectorstore.add_vectors', fake_add_vectors)
    monkeypatch.setattr('app.services.embeddings.embed_texts', lambda texts: [[0.1]*8 for _ in texts])

    res = index_documents([str(good), str(empty)])
    # good should be indexed
    files = res.get('files', [])
    assert any(f['file'] == 'good.pdf' for f in files)
    # empty should produce an error
    errors = res.get('errors', [])
    assert any(e['file'] == 'empty.pdf' for e in errors)

    # verify metadata captured
    assert captured['calls'], "add_vectors should have been called"
    first_call = captured['calls'][0]
    metas = first_call['metadatas']
    assert any(m['source'] == 'good.pdf' for m in metas)
    assert any('page' in m for m in metas)


def test_index_documents_handles_invalid_pdf(tmp_path, monkeypatch):
    # create a non-pdf file
    bad = tmp_path / "bad.txt"
    bad.write_text("not a pdf")

    # monkeypatch vectorstore to avoid external calls
    monkeypatch.setattr('app.services.vectorstore.get_or_create_collection', lambda name: object())
    monkeypatch.setattr('app.services.vectorstore.add_vectors', lambda *a, **k: None)
    monkeypatch.setattr('app.services.embeddings.embed_texts', lambda texts: [[0.1]*8 for _ in texts])

    res = index_documents([str(bad)])
    assert res['errors'], "invalid PDF should produce errors"
*** End Patch