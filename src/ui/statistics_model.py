"""Read-only summaries of pipeline artifacts; never load evaluation models."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from src.processing.alignment.sentences import parse_alignment

STAGES = {'word_alignment':'Связи слов', 'corpus':'Корпус',
          'translation_quality':'COMETKiwi', 'review_candidates':'Кандидаты', 'mqm_reports':'MQM'}


def manifest(root):
    base=(Path(root)/'data').resolve()
    if not base.is_dir():return ()
    return tuple(sorted((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in base.rglob('*')
                        if p.is_file() and p.suffix.lower() in ('.json','.align','.txt')
                        and 'ui_jobs' not in p.parts and p.resolve().is_relative_to(base)))


def flatten(value, prefix=''):
    result={}
    if isinstance(value,dict):
        for key,item in value.items():result.update(flatten(item,f'{prefix}.{key}' if prefix else key))
    elif value is None or type(value) in (bool,int,float):
        if type(value) is float and not math.isfinite(value):raise ValueError('Нечисловая метрика NaN/Infinity')
        result[prefix]=value
    return result


def distribution(values, prefix):
    if not values:return {prefix+'.count':0, prefix+'.mean':None, prefix+'.median':None}
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in values):
        raise ValueError('Некорректные числовые данные')
    values=sorted(values)
    return {prefix+'.count':len(values),prefix+'.mean':mean(values),prefix+'.median':median(values),
            prefix+'.min':values[0],prefix+'.max':values[-1],
            prefix+'.p10':values[math.floor(.1*(len(values)-1))],prefix+'.p90':values[math.floor(.9*(len(values)-1))]}


def _alignment(groups):
    paired=[g for g in groups if g['source_indices'] and g['target_indices']]
    result={'groups.total':len(groups),'groups.paired':len(paired),
            'groups.source_only':sum(bool(g['source_indices']) and not g['target_indices'] for g in groups),
            'groups.target_only':sum(bool(g['target_indices']) and not g['source_indices'] for g in groups)}
    result.update({'groups.type.'+k:n for k,n in Counter(f"{len(g['source_indices'])}:{len(g['target_indices'])}" for g in groups).items()})
    for side in ('source','target'):result[side+'.sentences']=sum(len(g[side+'_indices']) for g in groups)
    result.update(distribution([g['cost'] for g in paired],'cost.paired'))
    return result


def _word_metrics(data):
    result=flatten(data.get('summary',{}),'summary')
    blocks=data['blocks']
    groups=[dict(source_indices=b['source']['sentence_indices'],target_indices=b['target']['sentence_indices'],cost=b['vecalign_cost']) for b in blocks]
    result.update({'alignment.'+k:v for k,v in _alignment(groups).items()})
    result['coverage.computed_groups']=sum(b['word_alignment']['status']=='computed' for b in blocks)
    for method in ('inter','mwmf','itermax'):
        computed=[b for b in blocks if b['word_alignment']['status']=='computed' and method in b['word_alignment']['methods']]
        if not computed:continue
        all_links=[l for b in computed for l in b['word_alignment']['methods'][method]]
        result[method+'.computed_groups']=len(computed)
        result[method+'.accepted_links']=len(all_links)
        for side in ('source','target'):
            eligible={i for b in computed for i in b[side]['token_ids'] if not data[side]['tokens'][i]['is_punctuation']}
            linked={l[side+'_token_id'] for b in computed for l in b['word_alignment']['methods'][method]} & eligible
            prefix=f'{method}.{side}'
            result.update({prefix+'.eligible_tokens':len(eligible),prefix+'.linked_tokens':len(linked),
                           prefix+'.linked_fraction':len(linked)/len(eligible) if eligible else None})
            best={}
            for link in all_links:
                if 'similarity' in link:
                    tid=link[side+'_token_id'];best[tid]=max(best.get(tid,-1),link['similarity'])
            scored=bool(best) and all('similarity' in link for link in all_links)
            result[prefix+'.similarity_weighted_fraction']=sum(best.get(i,0) for i in eligible)/len(eligible) if eligible and scored else None
        records=[r for b in computed for r in b['word_alignment'].get('link_evidence',{}).get(method,[])]
        if records:
            result[method+'.proposed_links']=len(records)
            result[method+'.rejected_links']=sum(not r['accepted'] for r in records)
            result[method+'.secondary_links']=sum(r['accepted'] and r['role']=='secondary' for r in records)
            result.update({method+'.rejection.'+reason:n for reason,n in Counter(reason for r in records for reason in r['reasons']).items()})
        result.update(distribution([l['similarity'] for b in computed for l in b['word_alignment']['methods'][method] if 'similarity' in l],method+'.similarity'))
    for side in ('source','target'):
        result[side+'.tokens']=len(data[side]['tokens'])
        result[side+'.sentences']=len(data[side]['sentences'])
    return result


def _extract(stage,data):
    if stage=='word_alignment':
        if data.get('schema_version')!='1.0':raise ValueError('Неизвестная версия связей слов')
        return _word_metrics(data),data['processing_status'],{'backend':data.get('backend',{}),'method':data.get('selected_method')}
    if stage=='corpus':
        if data.get('schema_version')!=2:raise ValueError('Ожидается корпус версии 2')
        return {'segments':data['segment_count']},data['word_alignment_status'],{'method':data.get('selected_word_method')}
    if stage=='translation_quality':
        if data.get('schema_version')!=1:raise ValueError('Неизвестная версия COMETKiwi')
        windows=data['windows'];scored=[w for w in windows if w['verdict']['status']=='scored']
        metrics=flatten(data.get('summary',{}),'summary')
        metrics.update(flatten(data.get('inference',{}),'inference'))
        metrics.update(distribution([w['verdict']['score'] for w in scored],'score'))
        metrics.update({'windows.total':len(windows),'windows.scored':len(scored),
                        'windows.scored_fraction':len(scored)/len(windows) if windows else None})
        return metrics,'complete' if len(scored)==len(windows) else 'partial',{'model':data.get('model',{}),'windows':data.get('window_config',{})}
    if stage=='review_candidates':
        if data.get('schema_version')!=1:raise ValueError('Неизвестная версия кандидатов')
        metrics=flatten(data['summary'],'summary')
        metrics.update(distribution([c['priority'] for c in data['candidates']],'priority'))
        metrics.update({'signals.'+k:n for k,n in Counter(s['code'] for c in data['candidates'] for s in c['signals']).items()})
        groups=data['summary']['groups']
        metrics['candidate_group_fraction']=len(data['candidates'])/groups if groups else None
        return metrics,'generated',{'rules':data.get('analysis_version'),'configuration':data.get('configuration',{}),'windows':data.get('window_config',{})}
    if data.get('schema_version') not in (1,2):raise ValueError('Неизвестная версия MQM')
    metrics=flatten(data['metrics'])
    fragments=data['fragments']
    metrics['runtime.seconds']=sum(f.get('elapsed_seconds',0) for f in fragments if not f.get('reused',False))
    metrics['runtime.reused_fragments']=sum(bool(f.get('reused',False)) for f in fragments)
    metrics.update(flatten(dict(Counter(f['status'] for f in fragments)),'fragment_status'))
    metrics.update(flatten(dict(Counter({k:sum(f.get('confirmation',{}).get(k,0) for f in fragments)
                                        for k in ('requested','confirmed','dismissed','uncertain')})),'confirmation'))
    return metrics,data['status'],{'model':data.get('model',{}),'selection':data.get('selection',{}),'windows':data.get('window_config',{})}


def collect_statistics(root):
    root=Path(root).resolve();base=root/'data'
    records=[];issues=[];hashes={}
    def safe(path):
        if not path.resolve().is_relative_to(base.resolve()):raise ValueError('Файл за пределами data/')
        return path
    def sha(path):
        path=safe(path).resolve()
        if path not in hashes:
            h=hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            hashes[path]=h.hexdigest()
        return hashes[path]
    for stage in STAGES:
        for path in sorted((base/stage).glob('*.json')):
            if '.diagnostics.' in path.name or '.selected-' in path.name:continue
            try:
                safe(path)
                with path.open(encoding='utf-8-sig') as stream:data=json.load(stream)
                if not isinstance(data,dict):raise ValueError('Ожидается JSON-объект')
                if stage=='mqm_reports' and data.get('selection',{}).get('group_indices') is not None:continue
                documents=data.get('documents',data) if stage in ('corpus','mqm_reports') else data
                pair=tuple(data.get(side+'_document') or documents[side]['document_id'] for side in ('source','target'))
                if any(not isinstance(p,str) or not p for p in pair):raise ValueError('Нет идентификаторов пары')
                metrics,status,profile=_extract(stage,data)
                flatten(metrics)  # Refuse NaN/Infinity in computed as well as saved metrics.
                mode=data.get('window_config',{}).get('strategy','fixed') if stage in ('translation_quality','review_candidates','mqm_reports') else 'shared'
                if mode not in ('fixed','adaptive','shared'):raise ValueError('Неизвестный режим контекста')
                warnings=[];verified=0;stale=False;dependencies=[]
                for entry in data.get('inputs',{}).values():
                    if not isinstance(entry,dict) or not entry.get('sha256'):continue
                    raw=str(entry.get('path','')).replace('\\','/')
                    dep=Path(raw)
                    if not dep.is_absolute():dep=root/dep
                    if not dep.exists() and '/data/' in raw:dep=root/'data'/raw.split('/data/',1)[1]
                    if not dep.is_file() or not dep.resolve().is_relative_to(base.resolve()):
                        warnings.append('Вход недоступен для сверки: '+raw);continue
                    verified+=1
                    dependencies.append(str(dep.resolve()))
                    if sha(dep)!=entry['sha256']:
                        stale=True;warnings.append('Изменился вход: '+str(dep.relative_to(root)))
                fingerprints={side:documents.get(side,{}).get('fingerprint') for side in ('source','target')}
                records.append(dict(stage=stage,source=pair[0],target=pair[1],mode=mode,path=str(path.relative_to(root)),
                                    mtime_ns=path.stat().st_mtime_ns,metrics=metrics,status=status,profile=profile,
                                    fingerprints=fingerprints,stale=stale,verified_inputs=verified,warnings=warnings,
                                    dependencies=dependencies,alignment_fingerprint=data.get('sentence_alignment_fingerprint')))
            except (ValueError,OSError,KeyError,TypeError,IndexError,AttributeError) as error:
                issues.append({'file':str(path.relative_to(root)),'error':str(error)})
    # Choose the latest full artifact per pair/stage/mode; never add repeated runs together.
    latest={}
    for record in records:
        key=tuple(record[k] for k in ('source','target','stage','mode'))
        if key not in latest or record['mtime_ns']>latest[key]['mtime_ns']:latest[key]=record
    records=list(latest.values())
    normalized={};text_metrics={}
    for pair in {(r['source'],r['target']) for r in records}:
        group=[r for r in records if (r['source'],r['target'])==pair]
        for side in ('source','target'):
            reference=next((r['fingerprints'][side] for stage in ('word_alignment','corpus','review_candidates','mqm_reports')
                            for r in group if r['stage']==stage and r['fingerprints'][side]),None)
            name=pair[0 if side=='source' else 1]
            if name not in normalized:
                path=base/'normalized'/f'{name}.json'
                normalized[name]=None
                if path.is_file():
                    try:
                        safe(path)
                        with path.open(encoding='utf-8-sig') as stream:raw=json.load(stream)
                        from src.processing.alignment.words import _document
                        document=_document(raw)
                        normalized[name]=document['fingerprint']
                        text_metrics[name]={'normalized.sentences':document['sentence_count'],
                                            'normalized.tokens':document['token_count'],
                                            'normalized.characters':len(document['text'])}
                        for category in ('raw','cleaned'):
                            text_path=base/category/f'{name}.txt'
                            if text_path.is_file():
                                safe(text_path)
                                with text_path.open(encoding='utf-8-sig') as stream:
                                    text_metrics[name][category+'.characters']=sum(len(chunk) for chunk in iter(lambda:stream.read(1024*1024),''))
                    except (ValueError,OSError,KeyError,TypeError) as error:
                        issues.append({'file':str(path),'error':str(error)})
            reference=normalized[name] or reference
            for r in group:
                if reference and r['fingerprints'][side] and reference!=r['fingerprints'][side]:
                    r['stale']=True;r['warnings'].append('Версия текста не совпадает с текущими нормализованными данными/связями слов: '+side)
    # Vecalign is also available before word alignment/corpus have been generated.
    pairs={(r['source'],r['target']) for r in records}
    from src.processing.pipeline.config import SOURCE
    names={p.stem for p in (base/'normalized').glob('*.json')}
    for path in (base/'aligned').glob('*.align'):
        matches=[(name,path.stem[len(name)+1:]) for name in names if path.stem.startswith(name+'_') and path.stem[len(name)+1:] in names]
        if len(matches)==1:pairs.add(matches[0])
        elif path.stem.startswith(SOURCE+'_'):pairs.add((SOURCE,path.stem[len(SOURCE)+1:]))
        elif len(matches)>1:issues.append({'file':str(path.relative_to(root)),'error':'Неоднозначные имена пары; нужен JSON результата с идентификаторами документов'})
    alignment_versions={}
    for source,target in sorted(pairs):
        if source in text_metrics or target in text_metrics:
            metrics={side+'.'+k:v for side,name in [('source',source),('target',target)] for k,v in text_metrics.get(name,{}).items()}
            records.append(dict(stage='texts',source=source,target=target,mode='shared',path='data/normalized/',
                                mtime_ns=max((base/'normalized'/f'{n}.json').stat().st_mtime_ns for n in (source,target) if n in text_metrics),
                                metrics=metrics,status='current',profile={},fingerprints={'source':normalized.get(source),'target':normalized.get(target)},
                                stale=False,verified_inputs=0,warnings=[]))
        path=base/'aligned'/f'{source}_{target}.align'
        if not path.is_file():continue
        try:
            safe(path)
            groups=parse_alignment(path.read_text(encoding='utf-8-sig'))
            from src.processing.alignment.words import _fingerprint
            alignment_versions[(source,target)]=_fingerprint(groups)
            metrics=_alignment(groups)
            records.append(dict(stage='aligned',source=source,target=target,mode='shared',path=str(path.relative_to(root)),
                                mtime_ns=path.stat().st_mtime_ns,metrics=metrics,status='parsed',profile={},fingerprints={},
                                stale=False,verified_inputs=0,warnings=[]))
        except (ValueError,OSError) as error:issues.append({'file':str(path.relative_to(root)),'error':str(error)})
    for r in records:
        current=alignment_versions.get((r['source'],r['target']))
        if current and r.get('alignment_fingerprint') and r['alignment_fingerprint']!=current:
            r['stale']=True;r['warnings'].append('Группы Vecalign изменились после создания результата')
    # Propagate known stale dependencies even when their output bytes have not changed yet.
    for _ in records:
        bad={str((root/r['path']).resolve()) for r in records if r['stale']}
        changed=False
        for r in records:
            if r['stale']:continue
            dependency_stale=any(p in bad for p in r.get('dependencies',[]))
            if r['stage']=='corpus':
                dependency_stale=dependency_stale or any(w['stage']=='word_alignment' and w['source']==r['source']
                                                        and w['target']==r['target'] and w['stale'] for w in records)
            if dependency_stale:
                r['stale']=True;r['warnings'].append('Устарел результат предыдущего этапа');changed=True
        if not changed:break
    return {'records':records,'issues':issues}


def key_statistics(records, targets):
    """Headline means, ranges and MQM totals with missing values and coverage."""
    result=[]
    for target in targets:
        stages={r['stage']:r for r in records if r['target']==target}
        def value(stage,key):return stages.get(stage,{}).get('metrics',{}).get(key)
        method=stages.get('word_alignment',{}).get('profile',{}).get('method')
        fractions=[value('word_alignment',f'{method}.{side}.linked_fraction') for side in ('source','target')]
        mqm=stages.get('mqm_reports',{}).get('metrics',{})
        errors=mqm.get('unique_error_proposals')
        unknown=mqm.get('observations_by_kind.uncertain',0)
        alignment=mqm.get('observations_by_kind.alignment_issue',0)
        known_observations=any(k.startswith('observations_by_kind.') for k in mqm) or mqm.get('unique_observations')==0
        warnings=errors+unknown+alignment if errors is not None and known_observations else None
        observations=mqm.get('unique_observations')
        if mqm.get('coverage.analyzed_fragments',mqm.get('coverage.analyzed_groups'))==0:
            warnings=errors=observations=None
        costs={}
        for statistic in ('mean','min','max'):
            cost=value('aligned',f'cost.paired.{statistic}')
            if cost is None:cost=value('word_alignment',f'alignment.cost.paired.{statistic}')
            costs['vecalign_'+statistic]=cost
        total=value('word_alignment','summary.block_count')
        computed=value('word_alignment',f'{method}.computed_groups')
        result.append({'target':target,**costs,
                       'word_similarity_mean':value('word_alignment',f'{method}.similarity.mean'),
                       'word_similarity_min':value('word_alignment',f'{method}.similarity.min'),
                       'word_similarity_max':value('word_alignment',f'{method}.similarity.max'),
                       'word_coverage_mean':mean(fractions) if all(type(f) in (int,float) for f in fractions) else None,
                       'word_computed_fraction':computed/total if computed is not None and total else None,
                       'word_method':method,'comet_mean':value('translation_quality','score.mean'),
                       'comet_min':value('translation_quality','score.min'),
                       'comet_max':value('translation_quality','score.max'),
                       'comet_scored_fraction':value('translation_quality','windows.scored_fraction'),
                       'candidate_priority_max':value('review_candidates','priority.max'),
                       'candidate_priority_mean':value('review_candidates','priority.mean'),
                       'mqm_warnings':warnings,'mqm_error_proposals':errors,
                       'mqm_observations':observations,
                       'mqm_total':errors+observations if errors is not None and observations is not None else None,
                       'mqm_uncertain':unknown if 'mqm_reports' in stages else None,
                       'mqm_alignment_issues':alignment if 'mqm_reports' in stages else None,
                       'mqm_source_word_fraction':value('mqm_reports','coverage.source_word_fraction'),
                       'mqm_status':stages.get('mqm_reports',{}).get('status'),
                       'includes_stale':any(r['stale'] for r in stages.values())})
    return result
