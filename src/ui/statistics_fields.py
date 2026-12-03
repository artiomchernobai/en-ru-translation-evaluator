"""Select non-redundant fields for display without altering saved statistics."""


def comparison_keys(records):
    keys={key for record in records for key in record['metrics']}
    aliases={
        'summary.scored':'windows.scored',
        'score.count':'windows.scored',
        'summary.block_count':'alignment.groups.total',
        'summary.computed_blocks':'coverage.computed_groups',
        'alignment.source.sentences':'source.sentences',
        'alignment.target.sentences':'target.sentences',
        'coverage.requested_groups':'coverage.requested_fragments',
        'coverage.analyzed_groups':'coverage.analyzed_fragments',
        'coverage.fully_completed_groups':'coverage.fully_completed_fragments',
        'mean_error_proposals_per_analyzed_group':'mean_error_proposals_per_analyzed_fragment',
        'document_rates_are_exhaustive':'coverage.entire_text_fully_analyzed',
    }
    for key in keys:
        if key.startswith('coverage.statuses.'):
            aliases[key]=key.replace('coverage.statuses.','fragment_status.',1)
    # Only known aliases are removed, and only when every available value agrees.
    # Equal values of different criteria (or different methods) are not duplicates.
    for alias,canonical in aliases.items():
        containing=[r['metrics'] for r in records if alias in r['metrics']]
        if containing and all(canonical in metrics and metrics[alias]==metrics[canonical] for metrics in containing):
            keys.discard(alias)
    methods=[r.get('profile',{}).get('method') for r in records]
    if methods and methods[0] in ('inter','mwmf','itermax') and all(m==methods[0] for m in methods):
        chosen=methods[0]+'.accepted_links'
        containing=[r['metrics'] for r in records if 'summary.selected_link_count' in r['metrics']]
        if containing and all(chosen in m and m[chosen]==m['summary.selected_link_count'] for m in containing):
            keys.discard('summary.selected_link_count')
    return sorted(keys)
