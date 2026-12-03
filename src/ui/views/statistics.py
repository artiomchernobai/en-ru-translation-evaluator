"""Compare existing translation artifacts with explicit coverage and provenance."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
from src.ui.statistics_model import STAGES, collect_statistics, manifest

TITLES={'texts':'Тексты','aligned':'Vecalign',**STAGES}
LABELS={
 'groups.total':'Групп предложений', 'groups.source_only':'Групп только с оригиналом',
 'groups.target_only':'Групп только с переводом','cost.paired.mean':'Средняя стоимость непустых пар Vecalign',
 'source.sentences':'Предложений оригинала','target.sentences':'Предложений перевода',
 'score.mean':'Средний COMETKiwi по оценённым окнам','score.median':'Медиана COMETKiwi',
 'windows.scored_fraction':'Доля окон, оценённых COMETKiwi',
 'candidate_group_fraction':'Доля групп с кандидатами', 'priority.mean':'Средний приоритет кандидатов',
 'unique_error_proposals':'Уникальных предложений ошибок MQM',
 'model_rechecked_error_proposals':'Предложений ошибок после повторной проверки моделью',
 'coverage.source_word_fraction':'Доля слов оригинала в обработанных фрагментах MQM',
 'coverage.fully_completed_fragments':'Полностью обработанных фрагментов MQM',
 'observed_errors_per_1000_document_source_words':'Найдено предложений ошибок на 1000 слов всего оригинала',
 'errors_per_1000_reviewed_fragment_source_words':'Предложений ошибок на 1000 слов проверенных фрагментов',
 'weighted_error_points':'Взвешенные баллы предложений ошибок',
 'runtime.seconds':'Время новых вызовов MQM в сохранённом запуске, с',
}
for method in ('inter','mwmf','itermax'):
    for side,label in [('source','оригинала'),('target','перевода')]:
        LABELS[f'{method}.{side}.linked_fraction']=f'{method}: доля связанных лексических токенов {label}'
NOTES={
 'texts':'Размер исходных, очищенных и нормализованных текстов и число предложений/токенов. Разница длины сама по себе не является показателем качества перевода.',
 'aligned':'Стоимость Vecalign не является вероятностью ошибки. Пропуск может быть реальным расхождением переводов или ошибкой выравнивания.',
 'word_alignment':'Покрытие считается по лексическим токенам только вычисленных групп, как отношение сумм, а не среднее процентов. Сходство и наличие связи не доказывают точность перевода.',
 'corpus':'Корпус объединяет данные предыдущих этапов; наличие файла не подтверждает качество перевода.',
 'translation_quality':'COMETKiwi оценивает всё окно: выше — лучше. Среднее взято только по scored, без нулей за пустые/слишком длинные окна. Перекрывающиеся окна не являются независимыми наблюдениями.',
 'review_candidates':'Кандидаты и их приоритет — сигналы для проверки, не подтверждённые ошибки и не вероятность ошибки.',
 'mqm_reports':'MQM содержит предложения модели, требующие проверки человеком. completed означает успешную обработку ответа. При частичном охвате частота по всему оригиналу не является оценкой полной частоты ошибок; выборка кандидатов смещена.',
}


@st.cache_data(show_spinner=False,max_entries=2)
def _load(root, signature):
    return collect_statistics(Path(root))


def _table(records, targets):
    by_target={r['target']:r for r in records}
    keys=sorted({k for r in records for k in r['metrics']})
    zero_prefixes=('signals.','groups.type.','fragment_status.','by_category.','by_severity.','observations_by_kind.')
    return pd.DataFrame([{'Метрика':LABELS.get(k,k),'Код':k,**{
        target:(by_target[target]['metrics'].get(k,0 if k.startswith(zero_prefixes) else None)
                if target in by_target else None) for target in targets}} for k in keys])


def render_statistics(root):
    st.subheader('Статистика · сравнение переводов')
    st.caption('Все числовые метрики существующих результатов. Отсутствующая оценка — пустая ячейка. Общий рейтинг не вычисляется: показатели имеют разные шкалы и смысл.')
    if st.button('Обновить статистику',key='statistics_refresh'):_load.clear()
    with st.spinner('Чтение результатов и проверка актуальности…'):
        result=_load(str(root.resolve()),manifest(root))
    records=result['records']
    if not records:
        st.info('Нет результатов для сравнения. Выполните выравнивание или этапы оценки перевода.')
        if result['issues']:st.dataframe(result['issues'],hide_index=True,width='stretch')
        return
    a,b,c=st.columns([3,2,2])
    source=a.selectbox('Оригинал',sorted({r['source'] for r in records}),key='statistics_source')
    modes=sorted({r['mode'] for r in records if r['source']==source and r['mode']!='shared'},key=lambda m:m!='adaptive') or ['fixed']
    mode=b.selectbox('Режим контекста',modes,format_func=lambda m:'Адаптивный' if m=='adaptive' else 'Фиксированный',key='statistics_mode')
    include_stale=c.checkbox('Включать устаревшие',value=False,key='statistics_stale')
    available=sorted({r['target'] for r in records if r['source']==source})
    targets=st.multiselect('Сравниваемые переводы',available,default=available,key='statistics_targets_'+source)
    if not targets:st.info('Выберите хотя бы один перевод.');return
    selected=[r for r in records if r['source']==source and r['target'] in targets and r['mode'] in ('shared',mode)]
    current=[r for r in selected if include_stale or not r['stale']]
    if any(r['stale'] for r in selected):st.warning('Обнаружены устаревшие результаты. По умолчанию они исключены из таблиц и графиков; подробности доступны в источниках данных.')
    original_versions={r.get('fingerprints',{}).get('source') for r in current if r.get('fingerprints',{}).get('source')}
    if len(original_versions)>1:st.warning('В результатах используются разные версии оригинала. Прямое сравнение метрик некорректно без пересчёта на общем тексте.')
    inventory=[{'Перевод':r['target'],'Этап':TITLES[r['stage']],'Режим':r['mode'],'Статус':r['status'],
                'Устарел':r['stale'],'Проверено входов по SHA-256':r['verified_inputs'],
                'Обновлён (Бухарест)':datetime.fromtimestamp(r['mtime_ns']/1e9,ZoneInfo('Europe/Bucharest')).isoformat(timespec='seconds'),
                'Файл':r['path'],'Замечания':'; '.join(r['warnings'])} for r in selected]
    overview=[]
    for target in targets:
        row={'Перевод':target}
        for stage,title in TITLES.items():
            item=next((r for r in current if r['stage']==stage and r['target']==target),None)
            row[title]=item['status'] if item else 'нет актуальных данных'
        overview.append(row)
    st.dataframe(overview,hide_index=True,width='stretch')
    tabs=st.tabs(list(TITLES.values())+['Источники данных'])
    for (stage,title),tab in zip(TITLES.items(),tabs):
        with tab:
            st.caption(NOTES[stage])
            items=[r for r in current if r['stage']==stage]
            if not items:st.info('Нет актуальных результатов этого этапа в выбранном режиме.');continue
            profiles={json.dumps(r['profile'],sort_keys=True,ensure_ascii=False) for r in items}
            if len(profiles)>1:st.warning('Параметры или модели различаются между переводами. Проверьте конфигурации перед сравнением.')
            table=_table(items,targets)
            shown=table.copy()
            def display(value):
                if pd.isna(value):return '—'
                if type(value) is bool:return 'да' if value else 'нет'
                if type(value) is float:return f'{value:.6g}'
                return str(value)
            for target in targets:shown[target]=shown[target].map(display)
            st.dataframe(shown,hide_index=True,width='stretch')
            numeric=[k for r in items for k,v in r['metrics'].items() if type(v) in (int,float)]
            if numeric:
                options=sorted(set(numeric))
                preferred={'texts':'target.normalized.sentences','aligned':'cost.paired.mean','word_alignment':'itermax.source.linked_fraction',
                           'translation_quality':'score.mean','review_candidates':'candidate_group_fraction','mqm_reports':'coverage.source_word_fraction','corpus':'segments'}.get(stage)
                metric=st.selectbox('Метрика на графике',options,index=options.index(preferred) if preferred in options else 0,
                                    format_func=lambda k:LABELS.get(k,k),key='statistics_metric_'+stage)
                chart=table.loc[table['Код']==metric,targets].T
                chart.columns=['Значение'];chart.index.name='Перевод'
                chart['Значение']=pd.to_numeric(chart['Значение'],errors='coerce')
                if chart['Значение'].notna().any():st.bar_chart(chart.dropna(),color='#5b9bd5')
            with st.expander('Модели и параметры расчёта'):
                st.json({r['target']:r['profile'] for r in items})
    with tabs[-1]:
        st.caption('Для каждой пары, этапа и режима выбран самый новый полный файл. Точечные MQM-отчёты и диагностика не подмешиваются в общую статистику. Доступные входы сверяются по хешу; недоступные входы проверить нельзя.')
        st.dataframe(inventory,hide_index=True,width='stretch')
        if result['issues']:
            st.warning('Некоторые файлы не прочитаны; остальные результаты доступны.')
            st.dataframe(result['issues'],hide_index=True,width='stretch')
    export={'schema_version':1,'source':source,'mode':mode,'translations':targets,
            'records':current,'issues':result['issues']}
    st.download_button('Скачать статистику JSON',json.dumps(export,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'),
                       file_name='translation-statistics.json',mime='application/json',key='statistics_download')
