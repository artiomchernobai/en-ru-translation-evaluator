"""Safe corpus replacement when Windows temporarily locks an existing result."""
import errno
import json
import os

import pytest

from src.processing.alignment import corpus


@pytest.fixture
def corpus_files(tmp_path):
    for lang, text in [('ru', 'Он читает.'), ('en', 'He reads.')]:
        (tmp_path / f'{lang}.json').write_text(json.dumps({
            'sentences': [{'sentence_id': 0, 'normalized_text': text}],
        }), encoding='utf-8')
    alignment = tmp_path / 'pair.align'
    alignment.write_text('[0]:[0]:0.2', encoding='utf-8')
    output = tmp_path / 'corpus' / 'pair.json'
    output.parent.mkdir()
    output.write_text('previous corpus', encoding='utf-8')
    return dict(source_json=tmp_path / 'ru.json', target_json=tmp_path / 'en.json',
                alignment_path=alignment, output=output,
                source_document='ru', target_document='en')


def permission_error(winerror=None):
    error = PermissionError(errno.EACCES, 'Access is denied')
    if winerror is not None:
        error.winerror = winerror
    return error


@pytest.mark.parametrize('winerror', [5, 32, 33])
def test_corpus_recovers_from_temporary_windows_lock(corpus_files, monkeypatch, winerror):
    replace = os.replace
    attempts, waits = [], []
    output = corpus_files['output']

    def temporarily_locked(temporary, destination):
        assert destination == output
        assert output.read_text(encoding='utf-8') == 'previous corpus'
        # A fully serialized corpus is available before attempting replacement.
        assert json.loads(temporary.read_text(encoding='utf-8'))['segment_count'] == 1
        attempts.append(temporary)
        if len(attempts) < 3:
            raise permission_error(winerror)
        replace(temporary, destination)

    monkeypatch.setattr(corpus.os, 'replace', temporarily_locked)
    monkeypatch.setattr(corpus.time, 'sleep', waits.append)
    result = corpus.CorpusBuilder().build_corpus(**corpus_files)
    assert json.loads(output.read_text(encoding='utf-8')) == result
    assert len(attempts) == 3
    assert len(set(attempts)) == 1
    assert waits == [0.1, 0.2]
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize('winerror, expected_attempts', [(5, 5), (32, 5), (33, 5), (None, 1)])
def test_corpus_access_failure_preserves_previous_result(
        corpus_files, monkeypatch, capsys, winerror, expected_attempts):
    attempts, waits = [], []
    output = corpus_files['output']

    def locked(temporary, destination):
        attempts.append(temporary)
        raise permission_error(winerror)

    monkeypatch.setattr(corpus.os, 'replace', locked)
    monkeypatch.setattr(corpus.time, 'sleep', waits.append)
    with pytest.raises(PermissionError, match='Не удалось сохранить корпус') as raised:
        corpus.CorpusBuilder().build_corpus(**corpus_files)
    assert raised.value.filename == str(output)
    assert raised.value.__cause__.errno == errno.EACCES
    assert output.read_text(encoding='utf-8') == 'previous corpus'
    assert list(output.parent.iterdir()) == [output]
    assert len(attempts) == expected_attempts
    assert len(waits) == expected_attempts - 1
    assert sum(waits) <= 1.5
    assert 'Corpus created' not in capsys.readouterr().out


def test_corpus_write_failure_preserves_previous_result(corpus_files, monkeypatch):
    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(corpus.json, 'dump', disk_full)
    with pytest.raises(OSError) as raised:
        corpus.CorpusBuilder().build_corpus(**corpus_files)
    assert raised.value.errno == errno.ENOSPC
    output = corpus_files['output']
    assert output.read_text(encoding='utf-8') == 'previous corpus'
    assert list(output.parent.iterdir()) == [output]
