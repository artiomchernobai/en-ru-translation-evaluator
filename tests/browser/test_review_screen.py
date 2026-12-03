"""Opt-in real browser regression: RUN_BROWSER_TESTS=1 pytest tests/browser -q."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
playwright = pytest.importorskip('playwright.sync_api')
pytestmark = pytest.mark.skipif(os.environ.get('RUN_BROWSER_TESTS') != '1', reason='Opt-in Chromium/Streamlit test')


@pytest.fixture
def application(tmp_path, request):
    from src.processing.alignment.words import WordAligner
    class Backend:
        metadata = {'name': 'browser-test'}
        def align_tokens(self, source, target):
            return {'itermax': [(0, 0), (1, 1)], 'inter': [(0, 0)], 'mwmf': [(0, 0), (1, 1)]}
    def doc(name, lang, texts):
        return {'document': name, 'language': lang, 'sentences': [
            {'sentence_id': i, 'normalized_text': text} for i, text in enumerate(texts)]}
    src = doc('test-source', 'ru', ['Он читает книгу.', 'Он читает книгу.', '😀 Мир! <script>alert(1)</script>'])
    if getattr(request, 'param', None) == 'one-sided':
        src['sentences'][0]['normalized_text'] = 'Он не читает книгу.'
    tgt = doc('test-target', 'en', ['He reads books.', 'He reads books.', '😀 World! <script>alert(1)</script>'])
    data = WordAligner(Backend()).align(src, tgt, [
        {'source_indices': [i], 'target_indices': [i], 'cost': .2} for i in range(3)])
    output = tmp_path/'data/word_alignment/test.json'
    if getattr(request, 'param', None) == 'weak':
        data['blocks'][0]['word_alignment']['token_map']['source'][1]['alternatives'] = [
            {'token_id':2,'similarity':.52}]
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    from src.processing.evaluation.windows import build_windows
    from src.processing.evaluation.engine import evaluate_windows
    class QualityBackend:
        metadata = {'name': 'browser-QE-test'}
        def predict(self, pairs):
            return [{'status': 'scored', 'score': .75} for _ in pairs]
    quality = evaluate_windows(build_windows(src, tgt, [
        {'source_indices': [i], 'target_indices': [i], 'cost': .2} for i in range(3)]), QualityBackend())
    quality.update(source_document=src['document'], target_document=tgt['document'], radius=1)
    from src.processing.analysis.candidates import collect_candidates
    candidates = collect_candidates(data, quality)
    candidate_output = tmp_path/'data/review_candidates/test.candidates.json'
    candidate_output.parent.mkdir(parents=True)
    candidate_output.write_text(json.dumps(candidates), encoding='utf-8')
    quality_output = tmp_path/'data/translation_quality/test.cometkiwi.json'
    quality_output.parent.mkdir(parents=True)
    quality_output.write_text(json.dumps(quality), encoding='utf-8')
    from src.processing.mqm.engine import analyze
    class MQMBrowserJudge:
        metadata={'name':'browser-local-MQM'}
        def judge(self,request):
            return {'findings':[{'category':'Accuracy/Mistranslation','severity':'minor','explanation':'Тестовое замечание.',
                    'source_spans':[{'sentence_index':0,'quote':'книгу'}],'target_spans':[{'sentence_index':0,'quote':'books'}]}] if request['center_group_index']==0 else []}
    mqm=analyze(candidates,MQMBrowserJudge(),max_fragments=1 if getattr(request,'param',None)=='mqm-partial' else 0)
    from src.processing.mqm.reports import compact_report
    corpus_path=tmp_path/'data/corpus/test.json';corpus_path.parent.mkdir(parents=True)
    corpus_path.write_text(json.dumps({'documents':{side:data[side] for side in ('source','target')}}))
    mqm['inputs']={kind:{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                   for kind,path in [('corpus',corpus_path),('candidates',candidate_output)]}
    mqm=compact_report(mqm)
    mqm_path=tmp_path/'data/mqm_reports/test.mqm.json';mqm_path.parent.mkdir(parents=True)
    mqm_path.write_text(json.dumps(mqm),encoding='utf-8')
    for document in (src, tgt):
        path = tmp_path/f"data/raw/{document['document']}.txt"
        path.parent.mkdir(exist_ok=True)
        path.write_text('\n\n'.join(s['normalized_text'] for s in document['sentences']), encoding='utf-8')
    jobs=tmp_path/'data/ui_jobs';jobs.mkdir()
    (jobs/'example.status.json').write_text(json.dumps({'state':'done'}))
    (jobs/'example.log').write_text('Test worker completed successfully.\n'*20)
    repo = Path(__file__).resolve().parents[2]
    script = tmp_path/'application.py'
    script.write_text(f'import sys\nsys.path.insert(0,{str(repo)!r})\nfrom src.ui.app import main\nfrom pathlib import Path\nmain(Path({str(tmp_path)!r}))\n')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    with (tmp_path/'server.log').open('w') as log:
        proc = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', str(script),
            '--server.address', '127.0.0.1', '--server.port', str(port), '--server.headless', 'true',
            '--browser.gatherUsageStats', 'false'], stdout=log, stderr=log, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        try:
            deadline = time.monotonic()+30
            while time.monotonic()<deadline:
                try:
                    with urllib.request.urlopen(url+'/_stcore/health', timeout=1) as response:
                        if response.status==200: break
                except OSError:
                    if proc.poll() is not None: pytest.fail((tmp_path/'server.log').read_text())
                    time.sleep(.1)
            else: pytest.fail('Streamlit did not become ready')
            yield url
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()


@pytest.mark.parametrize('application', ['weak'], indirect=True)
def test_weak_alternatives_are_distinct_and_can_be_disabled(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox']) as browser:
            page = browser.new_page(viewport={'width':1600,'height':1000})
            page.goto(application)
            page.get_by_role('button',name='Связи слов',exact=True).click()
            source,target=page.locator('section.pane').nth(0),page.locator('section.pane').nth(1)
            source.locator('[data-id="1"]').click()
            playwright.expect(target.locator('[data-id="1"]')).to_contain_class('related')
            playwright.expect(target.locator('[data-id="2"]')).to_contain_class('weak-related')
            assert '0.520' in target.locator('[data-id="2"]').get_attribute('title')
            page.get_by_text('Показывать слабые соответствия',exact=True).click()
            playwright.expect(page.get_by_label('Показывать слабые соответствия',exact=True)).not_to_be_checked()
            playwright.expect(target.locator('.weak-related')).to_have_count(0)


def test_statistics_page_reads_existing_artifacts_and_builds_comparison(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox']) as browser:
            page=browser.new_page(viewport={'width':1600,'height':1000})
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(application)
            page.get_by_role('button',name='Статистика',exact=True).click()
            playwright.expect(page.get_by_role('heading',name='Статистика · сравнение переводов',exact=True)).to_be_visible()
            headline=page.get_by_test_id('stMetric').filter(has_text='Средний COMETKiwi').get_by_test_id('stMetricValue')
            playwright.expect(headline).to_have_text('0.750')
            assert headline.evaluate('(e)=>parseFloat(getComputedStyle(e).fontSize)')>=28
            assert headline.bounding_box()['y']<page.get_by_role('tablist').bounding_box()['y']
            page.get_by_role('tab',name='COMETKiwi',exact=True).click()
            playwright.expect(page.get_by_role('tabpanel',name='COMETKiwi',exact=True).get_by_role('combobox',name='Метрика на графике',exact=True)).to_have_value('Средний COMETKiwi по оценённым окнам')
            playwright.expect(page.get_by_role('button',name='Скачать статистику JSON',exact=True)).to_be_visible()
            plot=page.get_by_role('tabpanel',name='COMETKiwi',exact=True).get_by_test_id('stVegaLiteChart')
            playwright.expect(plot).to_be_visible()
            box=plot.bounding_box()
            assert box['width']<=565 and box['height']>=500
            assert page.title()=='Анализ перевода'
            playwright.expect(page.get_by_role('button',name='Запуск',exact=True)).to_be_visible()
            assert not errors


def test_click_links_themes_layout_and_safe_text(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox']) as browser:
            page = browser.new_page(viewport={'width': 1600, 'height': 1000})
            errors, dialogs = [], []
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('dialog', lambda d: (dialogs.append(d.message), d.dismiss()))
            page.goto(application)
            page.get_by_role('button',name='Связи слов',exact=True).click()
            page.locator('.review').wait_for()
            page.wait_for_function("parseFloat(getComputedStyle(document.querySelector('h1')).fontSize) < 24")
            title = page.get_by_role('heading', name='Анализ перевода').bounding_box()
            header = page.get_by_test_id('stHeader').bounding_box()
            assert title['y'] >= header['y']+header['height']
            assert not page.get_by_text('Окно A', exact=True).count()
            source, target = page.locator('section.pane').nth(0), page.locator('section.pane').nth(1)
            source.locator('[data-id="1"]').click()
            playwright.expect(target.locator('[data-id="1"]')).to_contain_class('related')
            source.locator('[data-id="2"]').click()
            playwright.expect(page.get_by_role('status').last).to_contain_text('Связей не найдено')
            target.locator('[data-id="5"]').click()
            playwright.expect(source.locator('[data-id="5"]')).to_contain_class('related')
            assert source.locator('.text').inner_text().count('\n\n')==2
            assert '<script>alert(1)</script>' in source.locator('.text').inner_text()
            for theme, color in [('Dark', 'rgb(255, 255, 255)'), ('Light', 'rgb(0, 0, 0)')]:
                if not page.get_by_test_id('stMainMenuItem-theme-'+theme).is_visible():
                    page.get_by_role('button', name='Main menu').click()
                page.get_by_test_id('stMainMenuItem-theme-'+theme).click()
                playwright.expect(source.locator('[data-id="5"]')).to_contain_class('related')
                page.wait_for_function("document.documentElement.style.getPropertyValue('--reading-color') === "+repr('#ffffff' if theme=='Dark' else '#000000'))
                assert source.locator('.text').evaluate('(e)=>getComputedStyle(e).color')==color
                assert source.locator('[data-id="5"]').evaluate('(e)=>getComputedStyle(e).color')==color
            page.keyboard.press('Escape')
            before = page.locator('.review').bounding_box()['height']
            page.get_by_role('button', name='▴ Журнал выполнения', exact=True).click()
            page.set_viewport_size({'width': 1280, 'height': 720})
            playwright.expect(page.locator('.review')).to_be_visible()
            page.wait_for_timeout(250)
            assert page.locator('.review').bounding_box()['height'] < before
            assert page.locator('.review').bounding_box()['y']+page.locator('.review').bounding_box()['height'] <= page.get_by_test_id('stBottom').bounding_box()['y']
            page.get_by_role('combobox').nth(1).click()
            page.get_by_role('option', name='inter', exact=True).click()
            playwright.expect(source.locator('[data-id="1"]')).to_contain_class('unlinked')
            source.locator('[data-id="0"]').focus()
            page.keyboard.press('Enter')
            playwright.expect(target.locator('[data-id="0"]')).to_contain_class('related')
            assert not dialogs and not errors
            assert not page.get_by_test_id('stException').count()


def test_quality_window_navigation_and_scope(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox']) as browser:
            page = browser.new_page(viewport={'width': 1600, 'height': 1000})
            page.goto(application)
            page.get_by_role('button',name='Оценки COMETKiwi',exact=True).click()
            playwright.expect(page.get_by_text('Оценка всего окна · выше — лучше', exact=True)).to_be_visible()
            playwright.expect(page.get_by_test_id('stMetricValue')).to_have_text('0.7500')
            assert page.get_by_role('button', name='Предыдущий фрагмент', exact=True).is_disabled()
            page.get_by_role('button', name='Следующий фрагмент', exact=True).click()
            playwright.expect(page.get_by_text('2/3 · №1 · оценка окна 0.75', exact=True)).to_be_visible()
            page.get_by_role('button', name='Предыдущий фрагмент', exact=True).click()
            playwright.expect(page.get_by_text('1/3 · №0 · оценка окна 0.75', exact=True)).to_be_visible()
            playwright.expect(page.get_by_text('Все записи Vecalign, использованные для оценки окна', exact=True)).to_be_visible()
            playwright.expect(page.get_by_role('button', name='COMETKiwi — оценка перевода', exact=True)).to_have_count(1)
            assert not page.get_by_test_id('stException').count()


def test_candidate_evidence_highlighting_and_safe_text(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox']) as browser:
            page = browser.new_page(viewport={'width': 1600, 'height': 1000})
            dialogs = []
            page.on('dialog', lambda d: (dialogs.append(d.message), d.dismiss()))
            page.goto(application)
            page.locator('.st-key-navigation_buttons').get_by_role('button',name='Кандидаты на проверку',exact=True).click()
            playwright.expect(page.get_by_role('heading', name='Кандидаты на проверку', exact=True)).to_be_visible()
            playwright.expect(page.locator('.candidate-piece.active').first).to_be_visible()
            page.get_by_role('button', name='Следующий фрагмент', exact=True).click()
            playwright.expect(page.get_by_text('2/3 · №1 · приоритет 10', exact=True)).to_be_visible()
            page.get_by_role('button', name='Предыдущий фрагмент', exact=True).click()
            playwright.expect(page.get_by_text('1/3 · №0 · приоритет 10', exact=True)).to_be_visible()
            mode=page.get_by_role('combobox',name='Область просмотра',exact=True)
            if mode.evaluate('(el)=>el.tagName') == 'SELECT':
                mode.select_option(label='Весь текст')
            else:
                mode.click()
                page.get_by_role('option', name='Весь текст', exact=True).click()
            third=page.locator('.candidate-text[data-side="source"] [data-sentence="2"] .suspect').first
            playwright.expect(third).to_be_attached()
            third.click()
            playwright.expect(page.get_by_text('3/3 · №2 · приоритет 10', exact=True)).to_be_visible()
            playwright.expect(page.locator('.candidate-text[data-side="target"] [data-sentence="2"] .active').first).to_be_visible()
            assert '<script>alert(1)</script>' in page.locator('.candidate-text[data-side="source"]').inner_text()
            page.get_by_role('button', name='Предыдущий фрагмент', exact=True).click()
            playwright.expect(page.get_by_text('2/3 · №1 · приоритет 10', exact=True)).to_be_visible()
            page.screenshot(path='/tmp/full-candidate-reader.png')
            playwright.expect(page.get_by_text('Записи Vecalign и контекст окна', exact=True)).to_be_visible()
            playwright.expect(page.locator('.st-key-right_actions').get_by_role('button', name='Кандидаты на проверку', exact=True)).to_have_count(1)
            guide=page.get_by_role('heading',name='Признаки и баллы приоритета',exact=True)
            guide.scroll_into_view_if_needed()
            playwright.expect(guide).to_be_visible()
            assert not page.get_by_test_id('stException').count()
            assert not dialogs


@pytest.mark.parametrize('application', ['one-sided'], indirect=True)
def test_candidate_one_sided_evidence_and_highlight_change(application):
    with playwright.sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox']) as browser:
            page = browser.new_page(viewport={'width': 1600, 'height': 1000})
            page.goto(application)
            page.locator('.st-key-navigation_buttons').get_by_role('button',name='Кандидаты на проверку',exact=True).click()
            source = page.locator('.candidate-text[data-side="source"]')
            target = page.locator('.candidate-text[data-side="target"]')
            playwright.expect(source.locator('.active').first).to_be_visible()
            previous_focus = page.locator('.candidate-reader').evaluate('(el)=>el._focusKey')
            selector = page.get_by_role('combobox', name='Подсветка основания', exact=True)
            if selector.evaluate('(el)=>el.tagName') == 'SELECT':
                selector.select_option(label='negation_mismatch')
            else:
                selector.click()
                page.get_by_role('option', name='negation_mismatch', exact=True).click()
            playwright.expect(source.locator('.active')).to_have_count(1)
            playwright.expect(source.locator('.active')).to_have_text('не')
            playwright.expect(target.locator('.active')).to_have_count(0)
            assert ''.join(target.locator('.review-area').all_text_contents()) == 'He reads books.'
            playwright.expect(target.locator('.candidate-location-note')).to_be_visible()
            assert page.locator('.candidate-reader').evaluate('(el)=>el._focusKey') != previous_focus
            assert not page.get_by_test_id('stException').count()


def test_mqm_report_metrics_and_citations(application):
    with playwright.sync_playwright() as p:
        executable=os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox']) as browser:
            page=browser.new_page(viewport={'width':1600,'height':1000})
            page.goto(application)
            page.get_by_role('button',name='Отчёты MQM',exact=True).click()
            playwright.expect(page.get_by_role('heading',name='MQM · локальный анализ перевода',exact=True)).to_be_visible()
            playwright.expect(page.get_by_text('E1 · Accuracy/Mistranslation · minor: Тестовое замечание.',exact=True)).to_be_visible()
            playwright.expect(page.locator('.candidate-text[data-side="source"] [data-error]').first).to_have_text('книгу')
            playwright.expect(page.get_by_role('button',name='MQM — анализ локальной моделью',exact=True)).to_have_count(1)
            assert not page.get_by_test_id('stException').count()
            page.screenshot(path='/tmp/mqm-report-view.png')


@pytest.mark.parametrize('application', ['mqm-partial'], indirect=True)
def test_mqm_full_text_click_opens_verdict_and_unreviewed_candidate(application):
    with playwright.sync_playwright() as p:
        executable=os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
        with p.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox']) as browser:
            page=browser.new_page(viewport={'width':1600,'height':1000})
            page.goto(application)
            page.get_by_role('button',name='Отчёты MQM',exact=True).click()
            mode=page.get_by_role('combobox',name='Область просмотра MQM',exact=True)
            if mode.evaluate('(el)=>el.tagName')=='SELECT':mode.select_option(label='Весь текст')
            else:
                mode.click();page.get_by_role('option',name='Весь текст',exact=True).click()
            source=page.locator('.candidate-text[data-side="source"]')
            third=source.locator('[data-sentence="2"] .suspect').first
            playwright.expect(third).to_be_visible()
            third.click()
            playwright.expect(page.get_by_text('Для этого подозрительного фрагмента вердикт модели пока отсутствует.',exact=True)).to_be_visible()
            source.locator('[data-error]').first.click()
            playwright.expect(page.get_by_text('E1 · Accuracy/Mistranslation · minor: Тестовое замечание.',exact=True)).to_be_visible()
            selection=page.get_by_role('combobox',name='Замечание модели',exact=True)
            if selection.evaluate('(el)=>el.tagName')=='SELECT':
                playwright.expect(selection).to_contain_text('E1')
            else:
                playwright.expect(selection).to_have_value('E1 · minor · Accuracy/Mistranslation')
            assert not page.get_by_test_id('stException').count()
