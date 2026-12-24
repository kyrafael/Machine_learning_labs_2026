import pytest
import config
from step2_chunk import load_documents
from step4_retrieve import parse_query
import step5_generate as gen


@pytest.mark.parametrize('size', [500, 1500, 3000])
def test_chunks(size, monkeypatch):
    monkeypatch.setattr(config, 'CHUNK_SIZE', size)
    chunks = load_documents()
    assert len({c['metadata']['doc'] for c in chunks}) == 9
    assert len({c['id'] for c in chunks}) == len(chunks)
    assert all(0 < len(c['text']) <= size for c in chunks)


def test_filter():
    assert parse_query('@logging test', {'logging':'Logging Cheat Sheet'}) == ('test',['logging'])


def test_empty():
    assert gen.answer('test', None, [])['answer'] == gen.NO_ANSWER


def test_references(monkeypatch):
    monkeypatch.setattr(gen, 'llm', lambda messages: 'Test [1, 7]')
    hit = dict(text='test', similarity=1, metadata=dict(doc='test', title='A',section='B',url='https://example.org'))
    result = gen.answer('test', None, [hit])
    assert len(result['sources']) == 1 and result['warnings']
