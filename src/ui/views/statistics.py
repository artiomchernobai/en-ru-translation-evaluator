"""Compare existing translation artifacts with explicit coverage and provenance."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
from src.ui.statistics_model import STAGES, collect_statistics, manifest, key_statistics
from src.ui.statistics_labels import metric_labels, STATUSES, MODES, METHODS
from src.ui.statistics_fields import comparison_keys

TITLES={'texts':'Тексты','aligned':'Vecalign',**STAGES}
NOTES={
 'texts':'Размер исходных, очищенных и нормализованных текстов и число предложений/токенов. Разница длины сама по себе не является показателем качества перевода.',
 'aligned':'Стоимость Vecalign не является вероятностью ошибки. Пропуск может быть реальным расхождением переводов или ошибкой выравнивания.',
 'word_alignment':'Покрытие считается по лексическим токенам только вычисленных групп, как отношение сумм, а не среднее процентов. Сходство и наличие связи не доказывают точность перевода.',
 'corpus':'Корпус объединяет данные предыдущих этапов; наличие файла не подтверждает качество перевода.',
 'translation_quality':'COMETKiwi оценивает всё окно: выше — лучше. Среднее взято только по оценённым окнам, без нулей за пустые или слишком длинные окна. Перекрывающиеся окна не являются независимыми наблюдениями.',
 'review_candidates':'Кандидаты и их приоритет — сигналы для проверки, не подтверждённые ошибки и не вероятность ошибки.',
 'mqm_reports':'MQM содержит предложения модели, требующие проверки человеком. Статус «Обработано» означает успешную обработку ответа. При частичном охвате частота по всему оригиналу не является оценкой полной частоты ошибок; выборка кандидатов смещена.',
}


@st.cache_data(show_spinner=False,max_entries=2)
def _load(root, signature):
    return collect_statistics(Path(root))


def _table(records, targets):
    by_target={r['target']:r for r in records}
    keys=comparison_keys(records)
    zero_prefixes=('signals.','groups.type.','fragment_status.','by_category.','by_severity.','observations_by_kind.')
    labels=metric_labels(keys)
    return pd.DataFrame([{'Метрика':labels[k],'Код':k,**{
        target:(by_target[target]['metrics'].get(k,0 if k.startswith(zero_prefixes) else None)
                if target in by_target else None) for target in targets}} for k in keys])


def render_key_statistics(summaries):
    st.subheader('Ключевые показатели')
    def number(value):return '—' if value is None else f'{value:.3f}'
    def percent(value):return '—' if value is None else f'{value:.1%}'
    for start in range(0,len(summaries),2):
        columns=st.columns(min(2,len(summaries)-start))
        for column,summary in zip(columns,summaries[start:start+2]):
            with column, st.container(border=True):
                st.markdown('**'+summary['target']+'**')
                for row in range(3):
                    left,right=st.columns(2)
                    if row==0:
                        left.metric('Средняя стоимость Vecalign',number(summary['vecalign_mean']),help='Средняя стоимость групп с обеими сторонами. Не вероятность ошибки.')
                        right.metric('Среднее сходство слов',number(summary['word_similarity_mean']),help='Среднее косинусное сходство принятых связей выбранного метода, только там, где сохранены оценки сходства. Не оценка правильности перевода.')
                    elif row==1:
                        left.metric('Средний COMETKiwi',number(summary['comet_mean']),help='Среднее только по оценённым окнам. Выше — лучше; пропущенные окна не считаются нулями.')
                        right.metric('Предупреждения MQM','—' if summary['mqm_warnings'] is None else str(summary['mqm_warnings']),help='Уникальные предложения ошибок плюс неопределённые наблюдения и замечания к выравниванию. Допустимые варианты и отклонённые ответы не включаются. Это замечания модели, не ошибки, подтверждённые человеком.')
                    else:
                        left.metric('Максимальный приоритет','—' if summary['candidate_priority_max'] is None else f"{summary['candidate_priority_max']:g}",help='Максимум среди групп-кандидатов. Это баллы приоритета проверки, не процент вероятности ошибки.')
                        right.metric('Средний приоритет',number(summary['candidate_priority_mean']),help='Среднее по группам-кандидатам сохранённого отчёта, не по всему тексту и не по объединённым окнам. Если кандидатов нет, значение не вычисляется.')
                st.caption(f"Связи слов: {METHODS.get(summary['word_method'],'нет данных')} · обработано групп {percent(summary['word_computed_fraction'])}; среднее покрытие оригинала и перевода в вычисленных группах {percent(summary['word_coverage_mean'])}. Оценено окон COMETKiwi: {percent(summary['comet_scored_fraction'])}.")
                st.caption(f"MQM: {STATUSES.get(summary['mqm_status'],'нет данных')} · охват слов оригинала {percent(summary['mqm_source_word_fraction'])}.")
                if summary['includes_stale']:st.caption('Включены устаревшие результаты.')


def render_statistics(root):
    st.subheader('Статистика · сравнение переводов')
    st.caption('Сравнение показателей без повторяющихся полей. Отсутствующая оценка — пустая ячейка. Общий рейтинг не вычисляется: показатели имеют разные шкалы и смысл.')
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
    headlines=key_statistics(current,targets)
    render_key_statistics(headlines)
    inventory=[{'Перевод':r['target'],'Этап':TITLES[r['stage']],'Режим':MODES.get(r['mode'],'Неизвестный режим'),'Статус':STATUSES.get(r['status'],'Неизвестный статус'),
                'Устарел':r['stale'],'Проверено входов по SHA-256':r['verified_inputs'],
                'Обновлён (Бухарест)':datetime.fromtimestamp(r['mtime_ns']/1e9,ZoneInfo('Europe/Bucharest')).isoformat(timespec='seconds'),
                'Файл':r['path'],'Замечания':'; '.join(r['warnings'])} for r in selected]
    overview=[]
    for target in targets:
        row={'Перевод':target}
        for stage,title in TITLES.items():
            item=next((r for r in current if r['stage']==stage and r['target']==target),None)
            row[title]=STATUSES.get(item['status'],'Неизвестный статус') if item else 'нет актуальных данных'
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
            labels=dict(zip(table['Код'],table['Метрика']))
            shown=table.drop(columns='Код').copy()
            def display(value):
                if pd.isna(value):return '—'
                if type(value) is bool:return 'да' if value else 'нет'
                if type(value) is float:return f'{value:.6g}'
                return str(value)
            for target in targets:shown[target]=shown[target].map(display)
            st.dataframe(shown,hide_index=True,width='stretch')
            numeric=[k for r in items for k in table['Код'] if type(r['metrics'].get(k)) in (int,float)]
            if numeric:
                options=sorted(set(numeric))
                preferred={'texts':'target.normalized.sentences','aligned':'cost.paired.mean','word_alignment':'itermax.source.linked_fraction',
                           'translation_quality':'score.mean','review_candidates':'candidate_group_fraction','mqm_reports':'coverage.source_word_fraction','corpus':'segments'}.get(stage)
                metric=st.selectbox('Метрика на графике',options,index=options.index(preferred) if preferred in options else 0,
                                    format_func=lambda k,names=labels:names[k],key='statistics_metric_'+stage)
                chart=table.loc[table['Код']==metric,targets].T
                chart.columns=['Значение'];chart.index.name='Перевод'
                chart['Значение']=pd.to_numeric(chart['Значение'],errors='coerce')
                if chart['Значение'].notna().any():
                    with st.container(width=560,key='statistics_chart_'+stage):
                        st.bar_chart(chart.dropna(),height=520,width='stretch',color='#5b9bd5')
            with st.expander('Модели и параметры расчёта'):
                st.json({r['target']:r['profile'] for r in items})
    with tabs[-1]:
        st.caption('Для каждой пары, этапа и режима выбран самый новый полный файл. Точечные MQM-отчёты и диагностика не подмешиваются в общую статистику. Доступные входы сверяются по хешу; недоступные входы проверить нельзя.')
        st.dataframe(inventory,hide_index=True,width='stretch')
        if result['issues']:
            st.warning('Некоторые файлы не прочитаны; остальные результаты доступны.')
            st.dataframe(result['issues'],hide_index=True,width='stretch')
    export={'schema_version':1,'source':source,'mode':mode,'translations':targets,
            'records':current,'key_metrics':headlines,'issues':result['issues']}
    st.download_button('Скачать статистику JSON',json.dumps(export,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'),
                       file_name='translation-statistics.json',mime='application/json',key='statistics_download')
