"""Comparable summaries: real artifact schemas, missing data and provenance."""
from copy import deepcopy
import json
import os
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from streamlit.testing.v1 import AppTest
from src.processing.alignment.io import align_word_files
from src.processing.alignment.words import WordAligner, BlockTooLongError
from src.processing.alignment.corpus import CorpusBuilder
from src.processing.evaluation.windows import build_windows
from src.processing.evaluation.engine import evaluate_windows
from src.processing.analysis.candidates import collect_candidates
from src.processing.mqm.engine import analyze
from src.processing.mqm.reports import compact_report
from src.ui.statistics_model import collect_statistics, manifest


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')


def artifacts(root, target='version-a', score=.8):
    class Links:
        metadata={'name':'fake-links'}
        def __init__(self):self.n=0
        def align_tokens(self,s,t):
            self.n+=1
            if self.n==2:raise BlockTooLongError('test limit')
            return {m:[(0,0)] for m in ('inter','mwmf','itermax')}
    def doc(name,lang,text):return {'document':name,'language':lang,'sentences':[
        {'sentence_id':i,'normalized_text':t} for i,t in enumerate(text)]}
    src=doc('book','ru',['Книга.','Очень длинное предложение.'])
    tgt=doc(target,'en',['Book.','A very long sentence.'])
    source=root/'data/normalized/book.json';dest=root/f'data/normalized/{target}.json'
    save(source,src);save(dest,tgt)
    alignment=root/f'data/aligned/book_{target}.align';alignment.parent.mkdir(parents=True,exist_ok=True)
    alignment.write_text('[0]:[0]:0.2\n[1]:[1]:0.4\n')
    word_path=root/f'data/word_alignment/book_{target}.json'
    words=align_word_files(source,dest,alignment,word_path,aligner=WordAligner(Links()))
    CorpusBuilder().build_corpus(source,dest,alignment,root/f'data/corpus/book_{target}.json','book',target,word_alignment_path=word_path)
    windows=build_windows(src,tgt,[{'source_indices':[i],'target_indices':[i],'cost':cost} for i,cost in enumerate([.2,.4])],radius=0)
    quality=evaluate_windows(windows,SimpleNamespace(metadata={'name':'test-QE'},predict=lambda p:[
        {'status':'scored','score':score},{'status':'too_long','score':None}]))
    quality.update(source_document='book',target_document=target,radius=0,window_config={'strategy':'fixed','radius':0},inputs=deepcopy(words['inputs']))
    save(root/f'data/translation_quality/book_{target}.cometkiwi.json',quality)
    candidates=collect_candidates(words,quality,glossary=[])
    candidates['inputs']={'word_alignment':{'path':str(word_path),'sha256':hashlib.sha256(word_path.read_bytes()).hexdigest()}}
    save(root/f'data/review_candidates/book_{target}.candidates.json',candidates)
    backend=SimpleNamespace(metadata={'name':'test-MQM'},judge=Mock(side_effect=[{'findings':[]},ValueError('bad JSON')]))
    mqm=compact_report(analyze(candidates,backend,scope='all'))
    corpus=root/f'data/corpus/book_{target}.json'
    mqm['inputs']={'corpus':{'path':str(corpus),'sha256':hashlib.sha256(corpus.read_bytes()).hexdigest()}}
    save(root/f'data/mqm_reports/book_{target}.mqm.json',mqm)
    return words,quality,candidates,mqm


def record(result,stage,target='version-a',mode=None):
    return next(r for r in result['records'] if r['stage']==stage and r['target']==target and (mode is None or r['mode']==mode))


def test_metrics_keep_real_denominators_and_partial_mqm(tmp_path):
    artifacts(tmp_path);result=collect_statistics(tmp_path)
    assert not result['issues']
    word=record(result,'word_alignment')
    assert word['metrics']['itermax.source.eligible_tokens']==1
    assert word['metrics']['itermax.source.linked_fraction']==1
    assert word['status']=='partial'  # Skipped tokens do not become unlinked or zero scores.
    qe=record(result,'translation_quality')
    assert qe['metrics']['score.mean']==.8 and qe['metrics']['windows.scored_fraction']==.5
    mqm=record(result,'mqm_reports')
    assert mqm['status']=='partial'
    assert mqm['metrics']['coverage.source_word_fraction']<1
    assert mqm['metrics']['coverage.entire_text_fully_analyzed'] is False
    assert record(result,'aligned')['metrics']['cost.paired.mean']==pytest.approx(.3)
    assert record(result,'texts')['metrics']['source.normalized.sentences']==2


def test_latest_fixed_adaptive_selected_and_missing_are_not_mixed(tmp_path):
    _,qe,_,mqm=artifacts(tmp_path)
    adaptive=deepcopy(qe);adaptive['window_config']['strategy']='adaptive';adaptive['windows'][0]['verdict']['score']=.3
    save(tmp_path/'data/translation_quality/adaptive.json',adaptive)
    newer=deepcopy(qe);newer['windows'][0]['verdict']['score']=.6
    path=tmp_path/'data/translation_quality/newer.json';save(path,newer)
    os.utime(path,ns=(path.stat().st_atime_ns,path.stat().st_mtime_ns+1000000000))
    selected=deepcopy(mqm);selected['metrics']['unique_error_proposals']=999;selected['selection']['group_indices']=[0]
    save(tmp_path/'data/mqm_reports/selected-renamed.json',selected)
    result=collect_statistics(tmp_path)
    assert record(result,'translation_quality',mode='fixed')['metrics']['score.mean']==.6
    assert record(result,'translation_quality',mode='adaptive')['metrics']['score.mean']==.3
    assert record(result,'mqm_reports')['metrics']['unique_error_proposals']==0
    assert len([r for r in result['records'] if r['stage']=='mqm_reports'])==1


def test_changed_input_and_downstream_text_versions_are_flagged(tmp_path):
    artifacts(tmp_path)
    before=manifest(tmp_path)
    path=tmp_path/'data/normalized/book.json';data=json.loads(path.read_text());data['sentences'][0]['normalized_text']='Изменено.';save(path,data)
    assert manifest(tmp_path)!=before
    result=collect_statistics(tmp_path)
    assert record(result,'word_alignment')['stale']
    assert record(result,'corpus')['stale']
    assert record(result,'review_candidates')['stale']
    assert record(result,'mqm_reports')['stale']
    assert not record(result,'texts')['stale']


def test_malformed_nan_and_escaping_files_do_not_break_other_statistics(tmp_path):
    artifacts(tmp_path)
    path=tmp_path/'data/translation_quality/bad.json';path.write_text('{bad')
    outside=tmp_path/'outside.json';outside.write_text('{}')
    (tmp_path/'data/translation_quality/link.json').symlink_to(outside)
    _,qe,_,_=artifacts(tmp_path,target='version-b')
    qe['windows'][0]['verdict']['score']=float('nan')
    save(tmp_path/'data/translation_quality/book_version-b.cometkiwi.json',qe)
    result=collect_statistics(tmp_path)
    assert len(result['issues'])==3
    assert record(result,'translation_quality')['metrics']['score.mean']==.8


def test_changed_alignment_propagates_to_unchanged_downstream_outputs(tmp_path):
    artifacts(tmp_path)
    (tmp_path/'data/aligned/book_version-a.align').write_text('[0,1]:[0,1]:0.3\n')
    result=collect_statistics(tmp_path)
    for stage in ('word_alignment','corpus','translation_quality','review_candidates','mqm_reports'):
        assert record(result,stage)['stale'],stage
    assert not record(result,'aligned')['stale']


def test_vecalign_can_be_compared_before_word_alignment_or_evaluation(tmp_path):
    artifacts(tmp_path)
    for directory in ('word_alignment','corpus','translation_quality','review_candidates','mqm_reports'):
        for p in (tmp_path/'data'/directory).glob('*.json'):p.unlink()
    result=collect_statistics(tmp_path)
    assert not result['issues']
    assert record(result,'aligned')['source']=='book'
    assert record(result,'aligned')['metrics']['groups.total']==2


def test_similarity_weighted_coverage_uses_lexical_token_denominator(tmp_path):
    words,_,_,_=artifacts(tmp_path)
    for links in words['blocks'][0]['word_alignment']['methods'].values():
        links[0]['similarity']=.8
    save(tmp_path/'data/word_alignment/book_version-a.json',words)
    metrics=record(collect_statistics(tmp_path),'word_alignment')['metrics']
    assert metrics['itermax.source.similarity_weighted_fraction']==.8
    assert metrics['itermax.accepted_links']==1


def test_statistics_navigation_empty_and_two_translations(tmp_path):
    empty=AppTest.from_string(f'from pathlib import Path\nfrom src.ui.app import main\nmain(Path({str(tmp_path)!r}))').run()
    empty.button(key='nav_Статистика').click().run()
    assert not empty.exception
    assert any('Нет результатов' in i.value for i in empty.info)
    artifacts(tmp_path);artifacts(tmp_path,target='version-b',score=.6)
    app=AppTest.from_string(f'from pathlib import Path\nfrom src.ui.app import main\nmain(Path({str(tmp_path)!r}))',default_timeout=20).run()
    app.button(key='nav_Статистика').click().run()
    app.selectbox(key='statistics_mode').set_value('fixed').run()
    assert not app.exception
    assert any('version-a' in df.value.columns and 'version-b' in df.value.columns for df in app.dataframe)
    app.multiselect(key='statistics_targets_book').set_value(['version-b']).run()
    assert not app.exception
    assert any(list(df.value.columns)==['Метрика','version-b'] for df in app.dataframe)
    assert all('Код' not in df.value.columns for df in app.dataframe)
    table=next(df.value for df in app.dataframe if list(df.value.columns)==['Метрика','version-b'])
    assert not any(str(v).startswith(('source.','target.','summary.','coverage.')) for v in table['Метрика'])
    # The chart keeps its stored metric identity after changing the display label.
    app.selectbox(key='statistics_metric_texts').set_value('target.normalized.tokens').run()
    assert not app.exception


def test_metric_descriptions_cover_generated_results_and_unknown_keys_are_readable(tmp_path):
    from src.ui.statistics_labels import metric_label, metric_labels
    artifacts(tmp_path)
    keys={k for r in collect_statistics(tmp_path)['records'] for k in r['metrics']}
    assert not [key for key in keys if metric_label(key) is None]
    assert metric_label('source.cleaned.characters')=='Число символов оригинала после очистки'
    assert metric_label('target.normalized.sentences')=='Число предложений перевода после нормализации'
    extra=['groups.type.2:3','by_category.Accuracy/Omission','by_severity.critical',
           'itermax.rejection.low_similarity','normalization.severity_weights.critical']
    assert all(metric_label(key) for key in extra)
    labels=metric_labels(['future.unfamiliar.metric','future.other.metric'])
    assert len(set(labels.values()))==2
    assert all(label.startswith('Дополнительный показатель') for label in labels.values())


def test_duplicate_aliases_are_hidden_without_removing_distinct_or_conflicting_metrics():
    from src.ui.statistics_fields import comparison_keys
    records=[{'metrics':{'coverage.analyzed_groups':4,'coverage.analyzed_fragments':4,
                         'coverage.statuses.completed':3,'fragment_status.completed':3,
                         'by_severity.major':3,'by_severity.minor':3}}]
    before=deepcopy(records)
    keys=comparison_keys(records)
    assert 'coverage.analyzed_groups' not in keys and 'coverage.analyzed_fragments' in keys
    assert 'coverage.statuses.completed' not in keys and 'fragment_status.completed' in keys
    assert 'by_severity.major' in keys and 'by_severity.minor' in keys
    assert records==before  # Export and stored metrics remain complete.
    records.append({'metrics':{'coverage.analyzed_groups':5,'coverage.analyzed_fragments':2}})
    keys=comparison_keys(records)
    assert 'coverage.analyzed_groups' in keys and 'coverage.analyzed_fragments' in keys


def test_new_title_and_run_button_preserve_all_stage_submission(tmp_path):
    from unittest.mock import patch
    app=AppTest.from_string(f'from pathlib import Path\nfrom src.ui.app import main\nmain(Path({str(tmp_path)!r}))').run()
    assert app.title[0].value=='Анализ перевода'
    assert app.button(key='all').label=='Запуск'
    with patch('src.ui.components.jobs.submit') as submit:
        app.button(key='all').click().run()
    assert not app.exception
    assert submit.call_args.args[1]=='all'
    app.button(key='nav_Настройки').click().run()
    labels=[e.label for e in app.multiselect]+[e.label for e in app.selectbox]
    assert 'Документы для обработки' in labels
    assert not any('пайплайн' in text.lower() for text in labels+[e.value for e in app.caption])
