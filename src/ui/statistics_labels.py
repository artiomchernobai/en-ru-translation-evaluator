"""Russian descriptions for statistics; storage keys are never display labels."""
import re

METHODS={'inter':'Взаимный выбор ближайших слов','mwmf':'Выравнивание с максимальным суммарным сходством','itermax':'Итеративное уточнение связей'}
STATUSES={'complete':'Завершено','completed':'Обработано','partial':'Частично завершено',
          'partial_invalid':'Часть ответов отклонена','failed':'Ошибка обработки',
          'not_run_after_failure':'Не запущено после ошибки','not_analyzed':'Не проверено',
          'generated':'Сформировано','included':'Связи слов включены','not_computed':'Не вычислено',
          'computed':'Вычислено','current':'Текущие данные','parsed':'Файл прочитан',
          'scored':'Оценено','too_long':'Превышен лимит длины','empty_side':'Одна сторона пуста',
          'running':'Выполняется','skipped_too_long':'Пропущено из-за длины','not_applicable':'Нет пары предложений'}
MODES={'shared':'Общие данные','fixed':'Фиксированный','adaptive':'Адаптивный'}
SEVERITIES={'minor':'незначительные','major':'существенные','critical':'критические'}
CATEGORIES={'Accuracy/Mistranslation':'Искажение смысла','Accuracy/Omission':'Пропуск содержания',
            'Accuracy/Addition':'Добавление содержания','Terminology':'Терминология',
            'Fluency/Grammar':'Грамматика','Fluency/Spelling':'Орфография','Style/Register':'Стиль и регистр'}
SIGNALS={'sentence_gap':'Группы с отсутствующей стороной','high_vecalign_cost':'Высокая стоимость выравнивания предложений',
         'comet_unscored':'Нет оценки COMETKiwi','low_comet_window':'Низкая оценка COMETKiwi',
         'quantity_mismatch':'Расхождения чисел и величин','negation_mismatch':'Расхождения отрицаний',
         'terminology_mismatch':'Расхождения значимых понятий','unlinked_content':'Содержательные слова без связей',
         'word_alignment_uncertain':'Неоднозначное выравнивание слов','word_alignment_unavailable':'Выравнивание слов не вычислено'}
SUMMARY={'groups':'Всего групп предложений','candidate_groups':'Групп с кандидатами на проверку',
         'semantic_tasks':'Подготовлено задач смысловой проверки','semantic_groups_checked':'Групп, прошедших смысловую проверку',
         'signal_count':'Всего сигналов для проверки','review_fragments':'Различных фрагментов для проверки',
         'block_count':'Всего групп выравнивания слов','computed_blocks':'Групп с вычисленными связями слов',
         'sentence_gap_blocks':'Групп без пары предложений','skipped_too_long_blocks':'Групп слов, пропущенных из-за длины',
         'selected_link_count':'Принятых связей выбранного метода'}
COVERAGE={'total_groups':'Всего групп предложений','requested_groups':'Запрошено единиц проверки',
          'requested_fragments':'Запрошено фрагментов','requested_anchors':'Навигационных якорей в запросах',
          'analyzed_groups':'Обработано единиц проверки','analyzed_fragments':'Обработано фрагментов',
          'fully_completed_groups':'Единиц проверки без отклонённых ответов',
          'fully_completed_fragments':'Полностью обработанных фрагментов MQM',
          'group_fraction':'Доля групп, вошедших в обработанные фрагменты',
          'source_word_fraction':'Доля слов оригинала в обработанных фрагментах MQM',
          'entire_text_fully_analyzed':'Весь текст прошёл обработку без отклонённых ответов',
          'covered_groups':'Групп в обработанных фрагментах','fully_covered_groups':'Групп в полностью обработанных фрагментах',
          'computed_groups':'Групп с вычисленными связями слов'}
EXACT={
 'segments':'Групп предложений в корпусе','groups.total':'Всего групп предложений',
 'groups.paired':'Групп с обеими сторонами','groups.source_only':'Групп только с оригиналом',
 'groups.target_only':'Групп только с переводом','source.sentences':'Предложений оригинала',
 'target.sentences':'Предложений перевода','source.tokens':'Токенов оригинала','target.tokens':'Токенов перевода',
 'windows.total':'Всего окон COMETKiwi','windows.scored':'Окон с оценкой COMETKiwi',
 'windows.scored_fraction':'Доля окон, оценённых COMETKiwi',
 'inference.input_windows':'Окон, переданных на оценку','inference.unique_model_inputs':'Различных входных фрагментов модели',
 'candidate_group_fraction':'Доля групп с кандидатами',
 'source_words':'Слов во всём оригинале','reviewed_fragment_source_words':'Слов оригинала в проверенных фрагментах (без повторного подсчёта)',
 'unique_error_proposals':'Уникальных предложений ошибок MQM',
 'model_rechecked_error_proposals':'Предложений ошибок после повторной проверки моделью',
 'single_pass_error_proposals':'Предложений ошибок после одного прохода модели',
 'unique_observations':'Уникальных наблюдений модели','rejected_proposal_count':'Отклонённых записей ответа модели',
 'weighted_error_points':'Взвешенные баллы предложений ошибок',
 'acceptable_variations_per_1000_document_source_words':'Допустимых вариантов на 1000 слов всего оригинала',
 'observed_errors_per_1000_document_source_words':'Найдено предложений ошибок на 1000 слов всего оригинала',
 'observed_weighted_points_per_1000_document_source_words':'Баллов предложений ошибок на 1000 слов всего оригинала',
 'errors_per_1000_reviewed_fragment_source_words':'Предложений ошибок на 1000 слов проверенных фрагментов',
 'mean_error_proposals_per_analyzed_group':'Среднее число предложений ошибок на обработанную единицу проверки',
 'mean_error_proposals_per_analyzed_fragment':'Среднее число предложений ошибок на обработанный фрагмент',
 'document_rates_are_exhaustive':'Частоты рассчитаны по полностью обработанному тексту',
 'extrapolated_unreviewed_errors':'Оценка числа ошибок в непроверенном тексте',
 'runtime.seconds':'Время новых вызовов MQM в сохранённом запуске, с',
 'runtime.reused_fragments':'Фрагментов, взятых из сохранённого результата',
}


def _sentences(n):
    noun='предложений' if n%10==0 or n%10>=5 or 11<=n%100<=14 else ('предложение' if n%10==1 else 'предложения')
    return f'{n} {noun}'


def metric_label(key):
    if key in EXACT:return EXACT[key]
    if key.startswith('alignment.'):return metric_label(key.removeprefix('alignment.'))
    match=re.fullmatch(r'(source|target)\.(raw|cleaned|normalized)\.(characters|sentences|tokens)',key)
    if match:
        side,step,unit=match.groups()
        return f"Число {dict(characters='символов',sentences='предложений',tokens='токенов')[unit]} {'оригинала' if side=='source' else 'перевода'} {dict(raw='до очистки',cleaned='после очистки',normalized='после нормализации')[step]}"
    match=re.fullmatch(r'groups.type.(\d+):(\d+)',key)
    if match:return f'Группы: {_sentences(int(match[1]))} оригинала и {_sentences(int(match[2]))} перевода'
    for prefix,labels in [('summary.',SUMMARY),('coverage.',COVERAGE),('signals.',SIGNALS),('by_category.',CATEGORIES)]:
        if key.startswith(prefix):
            suffix=key[len(prefix):]
            if suffix in labels:return labels[suffix]
    for prefix in ('summary.','fragment_status.','coverage.statuses.'):
        if key.startswith(prefix) and key[len(prefix):] in STATUSES:
            return 'Число записей со статусом «'+STATUSES[key[len(prefix):]].lower()+'»'
    if key.startswith('by_severity.') and key[12:] in SEVERITIES:return 'Предложения ошибок: '+SEVERITIES[key[12:]]
    if key.startswith('normalization.severity_weights.') and key.removeprefix('normalization.severity_weights.') in SEVERITIES:
        return {'minor':'Вес незначительной ошибки','major':'Вес существенной ошибки','critical':'Вес критической ошибки'}[key.removeprefix('normalization.severity_weights.')]
    if key.startswith('observations_by_kind.'):
        suffix=key.removeprefix('observations_by_kind.')
        name={'uncertain':'Неопределённые наблюдения','alignment_issue':'Замечания к выравниванию','acceptable_variation':'Допустимые варианты перевода'}.get(suffix)
        if name:return name
    if key.startswith('confirmation.'):
        return {'requested':'Находок, отправленных на повторную проверку','confirmed':'Находок, подтверждённых повторной проверкой модели',
                'dismissed':'Находок, снятых после повторной проверки','uncertain':'Находок с неопределённым результатом повторной проверки'}.get(key.removeprefix('confirmation.'))
    parts=key.split('.')
    if parts[0] in METHODS:
        method=METHODS[parts[0]]
        rest='.'.join(parts[1:])
        names={'computed_groups':'обработано групп','accepted_links':'принятых связей','proposed_links':'предложенных моделью связей',
               'rejected_links':'отклонённых связей','secondary_links':'дополнительных связей',
               'rejection.low_similarity':'связей отклонено из-за низкого сходства','rejection.ambiguous':'связей отклонено из-за неоднозначности'}
        if rest in names:return method+': '+names[rest]
        if len(parts)==3 and parts[1] in ('source','target'):
            side='оригинала' if parts[1]=='source' else 'перевода'
            labels={'eligible_tokens':'лексических токенов в обработанных группах','linked_tokens':'связанных лексических токенов',
                    'linked_fraction':'доля связанных лексических токенов','similarity_weighted_fraction':'покрытие токенов с учётом сходства'}
            if parts[2] in labels:return method+': '+labels[parts[2]]+' '+side
        if rest.startswith('similarity.'):
            return _distribution(rest.removeprefix('similarity.'),'сходства принятых связей',method)
    for prefix,description in [('cost.paired.','стоимости непустых пар Vecalign'),('score.','оценки COMETKiwi'),('priority.','приоритета кандидатов')]:
        if key.startswith(prefix):
            if key=='score.mean':return 'Средний COMETKiwi по оценённым окнам'
            return _distribution(key[len(prefix):],description)
    return None


def _distribution(suffix,description,method=None):
    words={'count':'Число значений','mean':'Среднее значение','median':'Медиана','min':'Минимум','max':'Максимум',
           'p10':'Нижний десятый процентиль','p90':'Верхний девяностый процентиль'}
    if suffix not in words:return None
    return (method+': ' if method else '')+words[suffix]+' '+description


def metric_labels(keys):
    result={};unknown=0
    for key in sorted(keys):
        label=metric_label(key)
        if label is None:
            unknown+=1;label=f'Дополнительный показатель {unknown}'
        result[key]=label
    return result
