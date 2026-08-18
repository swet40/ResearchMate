import pytest
from types import SimpleNamespace

import app.services.retrieval as retrieval_mod
import app.services.agent as agent_mod
import app.services.generation as gen_mod


def test_retrieval_returns_topk_with_metadata(monkeypatch):
    # Mock embed_texts
    monkeypatch.setattr('app.services.embeddings.embed_texts', lambda texts: [[0.2,0.1,0.3]])

    # Mock collection and query_vectors
    fake_response = {
        'metadatas': [[{'source':'paper.pdf','page':3,'chunk_index':0},{'source':'paper.pdf','page':4,'chunk_index':1}]],
        'documents': [["chunk1 text","chunk2 text"]],
        'ids': [["id1","id2"]]
    }

    monkeypatch.setattr('app.services.vectorstore.get_or_create_collection', lambda name: object())
    monkeypatch.setattr('app.services.vectorstore.query_vectors', lambda collection, qvec, k=5: fake_response)

    res = retrieval_mod.retrieve("What methods were used?", k=2)
    assert res['count'] == 2
    assert res['results'][0]['metadata']['source'] == 'paper.pdf'
    assert 'document' in res['results'][0]


def test_agent_skips_retrieval_for_factoid(monkeypatch):
    # Force generate_freeform to return a known answer
    monkeypatch.setattr('app.services.generation.generate_freeform', lambda q: {'answer':'Paris'})

    result = agent_mod.run_agent("What is the capital of France?")
    # agent_log should indicate skipping retrieval
    assert any('Skipping retrieval' in s or 'Decision: retrieval_needed=False' in s for s in result['agent_log'])
    assert result['generation']['answer'] == 'Paris'


def test_agent_retrieves_and_generates(monkeypatch):
    # Mock retrieve_documents to return a small context
    fake_retrieval = {'results':[{'id':'1','document':'Dataset: X','metadata':{'source':'paper.pdf','page':2,'chunk_index':0}}],'count':1}
    monkeypatch.setattr('app.services.agent.retrieve_documents', lambda q, k=None: fake_retrieval)
    # Mock generation to return grounded answer
    monkeypatch.setattr('app.services.agent.generate_answer_from_context', lambda q, ctx: {'answer':'Dataset X','sources':[{'file':'paper.pdf','pages':[2]}]})

    result = agent_mod.run_agent("According to the uploaded research paper, what dataset was used?")
    assert any('Performing initial retrieval' in s for s in result['agent_log'])
    assert result['retrieval']['count'] == 1
    assert result['generation']['answer'] == 'Dataset X'


def test_generate_answer_calls_gemini_and_returns_sources(monkeypatch):
    # Prepare retrieved items
    retrieved = [
        {'id':'1','document':'Some evidence text','metadata':{'source':'paper.pdf','page':3,'chunk_index':0}},
        {'id':'2','document':'Other evidence','metadata':{'source':'paper.pdf','page':4,'chunk_index':1}}
    ]

    # Mock requests.post used in generation._call_gemini
    class DummyResp:
        def __init__(self, payload):
            self._payload = payload
        def raise_for_status(self):
            return None
        def json(self):
            return self._payload

    def fake_post(url, headers, json, timeout):
        return DummyResp({'candidates':[{'output':'Answer referencing sources.'}]})

    monkeypatch.setattr('app.services.generation.requests.post', fake_post)

    res = gen_mod.generate_answer("What do the papers say?", retrieved)
    assert 'answer' in res
    assert res['sources'] and res['sources'][0]['file'] == 'paper.pdf'
*** End Patch