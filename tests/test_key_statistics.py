from copy import deepcopy
import pytest
from streamlit.testing.v1 import AppTest
from src.ui.statistics_model import key_statistics
from src.processing.analysis.priorities import SIGNALS, priority_rows
from src.processing.analysis.candidates import collect_candidates
from test_candidates import pair
from test_statistics import artifacts


def records():
    def item(stage,metrics,profile=None):
        return {'target':'translation','stage':stage,'metrics':metrics,'profile':profile or {},'status':'partial','stale':False}
    return [item('aligned',{'cost.paired.mean':.3}),
            item('word_alignment',{'itermax.similarity.mean':.75,'itermax.source.linked_fraction':.8,
                                   'itermax.target.linked_fraction':.6}, {'method':'itermax'}),
            item('translation_quality',{'score.mean':.7,'windows.scored_fraction':.5}),
            item('review_candidates',{'priority.max':70,'priority.mean':35}),
            item('mqm_reports',{'unique_error_proposals':6,'unique_observations':7,
                               'observations_by_kind.uncertain':2,'observations_by_kind.alignment_issue':1,
                               'observations_by_kind.acceptable_variation':4,'coverage.analyzed_fragments':3,
                               'coverage.source_word_fraction':.25})]


def test_headline_values_and_warning_definition_preserve_missing_and_partial_data():
    data=records();before=deepcopy(data)
    summary,missing=key_statistics(data,['translation','missing'])
    assert summary['vecalign_mean']==.3
    assert summary['word_similarity_mean']==.75
    assert summary['word_coverage_mean']==pytest.approx(.7)
    assert summary['comet_mean']==.7
    assert summary['candidate_priority_max']==70 and summary['candidate_priority_mean']==35
    assert summary['mqm_warnings']==9  # No acceptable variations or raw duplicate findings.
    assert summary['mqm_status']=='partial' and summary['mqm_source_word_fraction']==.25
    assert missing['mqm_warnings'] is None and missing['comet_mean'] is None
    assert data==before
    data[-1]['metrics']['coverage.analyzed_fragments']=0
    assert key_statistics(data,['translation'])[0]['mqm_warnings'] is None


def test_key_cards_are_shown_before_detailed_tables(tmp_path):
    artifacts(tmp_path)
    app=AppTest.from_string(f'from pathlib import Path\nfrom src.ui.views.statistics import render_statistics\nrender_statistics(Path({str(tmp_path)!r}))').run()
    assert not app.exception
    metrics={m.label:m.value for m in app.metric}
    assert metrics['Средняя стоимость Vecalign']=='0.300'
    assert metrics['Средний COMETKiwi']=='0.800'
    assert metrics['Среднее сходство слов']=='—'  # Legacy fixture has links without scores.
    assert 'Максимальный приоритет' in metrics and 'Средний приоритет' in metrics
    assert metrics['Предупреждения MQM']=='0'


def test_priority_table_remains_available_without_results_and_without_candidates(tmp_path):
    script=f'from pathlib import Path\nfrom src.ui.views.candidates import render_candidates\nrender_candidates(Path({str(tmp_path)!r}))'
    app=AppTest.from_string(script).run()
    assert not app.exception
    table=app.dataframe[-1].value
    assert len(table)==len(SIGNALS)
    assert set(table['Признак'])=={row['Признак'] for row in priority_rows()}
    assert '3 или 0' in list(table['Баллы'])
    _,_,candidates,_=artifacts(tmp_path)
    candidates['candidates']=[];candidates['summary']['candidate_groups']=0
    import json
    path=tmp_path/'data/review_candidates/book_version-a.candidates.json'
    path.write_text(json.dumps(candidates))
    app=AppTest.from_string(script).run()
    assert not app.exception and len(app.dataframe[-1].value)==len(SIGNALS)


def test_engine_and_table_use_the_same_weight_catalog(monkeypatch):
    words,comet=pair(['1000 м.'],['2 km.'])
    label,weight,condition=SIGNALS['quantity_mismatch']
    monkeypatch.setitem(SIGNALS,'quantity_mismatch',(label,37,condition))
    result=collect_candidates(words,comet)
    signal=next(s for c in result['candidates'] for s in c['signals'] if s['code']=='quantity_mismatch')
    assert signal['weight']==37
    assert next(row for row in priority_rows() if row['Признак']==label)['Баллы']=='37'
