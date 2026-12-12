def validate_stm(row):
    if set(row) - {'objects','relations','model_version','resources'} or not isinstance(row.get('model_version'), str):
        raise ValueError('Malformed RGB-only STM response envelope')
    seen = set()
    for obj in row['objects']:
        if (set(obj) - {'id','candidates','bbox','mask','relative_depth','uncertainty','confidence'}
            or not isinstance(obj['id'], str) or not obj['id'] or obj['id'] in seen):
            raise ValueError('Malformed or duplicate STM object')
        seen.add(obj['id'])
        probs = obj['candidates']
        if (not probs or any(set(x) != {'label','probability'} or not isinstance(x['label'], str)
                            or not 0 <= x['probability'] <= 1 for x in probs)
            or len({x['label'] for x in probs}) != len(probs)
            or abs(sum(x['probability'] for x in probs)-1.) > .01):
            raise ValueError('STM candidate probabilities must form a normalized distribution')
        if ('bbox' in obj and (len(obj['bbox'])!=4 or obj['bbox'][0] > obj['bbox'][2]
                               or obj['bbox'][1] > obj['bbox'][3])):
            raise ValueError('Malformed STM box')
    for edge in row.get('relations',[]):
        if set(edge) - {'source','target','relation','confidence'} or (
            edge.get('source') not in seen or edge.get('target') not in seen
        ):
            raise ValueError('STM relation must refer to known object IDs')
    return row
