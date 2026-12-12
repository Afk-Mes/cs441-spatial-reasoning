"""Assemble a verified dataset and seal a public/private release."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
from PIL import Image

from examiner.independent import IndependentScene
from examiner.questions import candidates, pair_candidate, validate
from examiner.storage import read_json, read_rows, sha256, write_json, write_rows
from examiner.world import digest, view_recipe

SCHEMA_VERSION = 1
PAIR_EXPECTED_CHANGES = {
    'depth_swap': {'objects.0.xy', 'objects.1.xy'},
    'size_change': {'objects.0.size'}, 'camera_tilt': {'camera.elevation'},
    'camera_viewpoint': {'camera.yaw'},
    'color_change': {'objects.4.color'}, 'material_change': {'objects.0.roughness'},
    'identity_swap': {'objects.4.asset_id', 'objects.4.category'},
    'distractor_addition': {'objects.length', 'objects.7'},
    'partial_occlusion': {'objects.4.xy', 'objects.4.size'},
}
TARGETS_PER_VIEW = {'Q1':4, 'Q2':4, 'Q3':2, 'Q4':2, 'Q5':2, 'Q6':2, 'Q7':3, 'Q8':2, 'Q9':1}


def changes(a, b, path=''):
    if a == b:
        return set()
    if isinstance(a, dict) and isinstance(b, dict):
        return set().union(*(changes(a.get(key), b.get(key), f'{path}.{key}' if path else key)
                             for key in a.keys() | b.keys()))
    if path == 'objects':
        result = set()
        for key in range(max(len(a), len(b))):
            result |= changes(a[key] if key < len(a) else None, b[key] if key < len(b) else None,
                              f'{path}.{key}')
        return result | ({'objects.length'} if len(a) != len(b) else set())
    return {path}


def read_view(folder):
    record = read_json(folder / 'view.json')
    with np.load(folder / 'buffers.npz') as raw, np.load(folder / 'mesh.npz') as meshes:
        verifier = IndependentScene(record, dict(raw.items()), dict(meshes.items()))
    return record, verifier


def verify_pair(a, b, qa, qb):
    if not qa or not qb:
        return None, 'question_rejected'
    ra, rb = a['recipe'], b['recipe']
    kind = ra['intervention']
    delta = changes(ra, rb) - {'variant', 'view_id'}
    if ra['family_id'] != rb['family_id'] or ra['split'] != rb['split'] or delta != PAIR_EXPECTED_CHANGES[kind]:
        return None, 'intervention_delta'
    if (qa['natural_language_question'] != qb['natural_language_question']
        or qa['answer_options'] != qb['answer_options']):
        return None, 'prompt_not_matched'
    families = (a['objects'], b['objects'])
    target_change = []
    for before, after in zip(*families):
        target_change.append(dict(id=before['id'],
                                  pixel_area_delta=after['visible_pixels']-before['visible_pixels'],
                                  visible_fraction_delta=after['visible_fraction']-before['visible_fraction'],
                                  median_depth_delta_m=round(after['median_visible_depth']-before['median_visible_depth'],5)
                                    if all(o['median_visible_depth'] is not None for o in (before,after)) else None,
                                  projection_center_shift_px=[round(y-x,3) for x,y in zip(
                                      before['projected_center'],after['projected_center'])]))
    if kind == 'partial_occlusion' and a['objects'][0]['visible_fraction'] - b['objects'][0]['visible_fraction'] < .05:
        return None, 'insufficient_target_occlusion'
    changed = qa['answer'] != qb['answer']
    expected = kind == 'depth_swap'
    if changed != expected:
        return None, 'unexpected_answer_transition'
    pair_id = digest([ra['family_id'], 'valid-pair'])[:22]
    for q in (qa,qb):
        q['counterfactual_group_id'] = pair_id
    return dict(pair_id=pair_id, family_id=ra['family_id'], task=qa['question_type'], split=ra['split'],
                intervention=kind, answer_changed=changed, questions=[qa['question_id'], qb['question_id']],
                changed_recipe_fields=sorted(delta), observed_geometry_delta=target_change), None


def public_row(question):
    return dict(question_id=question['question_id'], image=f"images/{question['view_id']}.png",
                question_text=question['natural_language_question'],
                answer_schema=dict(type=question['answer_type'], options=question['answer_options']))


def clean_rgb(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        output = image.convert('RGB')
        output.info.clear()
        temp = target.with_suffix('.tmp')
        output.save(temp, format='PNG')
        temp.replace(target)


def compile_dataset(root, *, allow_incomplete=False):
    start = perf_counter()
    private = root / 'private_truth'
    public = root / 'public_questions'
    run = read_json(private / 'run.json')
    config = run['config']
    recipes = read_rows(private / 'families.jsonl')
    if len({r['layout_digest'] for r in recipes}) != len(recipes):
        raise ValueError('Duplicate base layouts')
    if len({r['family_id'] for r in recipes}) != len(recipes):
        raise ValueError('Duplicate family IDs')
    q, pairs, rejects, view_index, pair_rejects, counters = [], [], [], [], [], []
    counters_by_view = {}
    scene_paths, image_hashes = {}, set()
    for family in recipes:
        loaded = {}
        for variant in ('base','intervention'):
            recipe = view_recipe(family, variant)
            folder = private / 'views' / recipe['view_id']
            if not (folder / 'view.json').exists():
                if allow_incomplete:
                    continue
                raise FileNotFoundError(folder)
            record, independent = read_view(folder)
            if record['recipe'] != recipe:
                raise ValueError(f'View recipe does not match family: {folder.name}')
            loaded[variant] = record, independent
            scene_paths[record['recipe']['view_id']] = folder
            output = public / 'images' / f'{folder.name}.png'
            clean_rgb(folder / 'rgb.png', output)
            pixel_hash = sha256(output)
            if pixel_hash in image_hashes:
                raise ValueError(f'Exact duplicate image: {folder.name}')
            image_hashes.add(pixel_hash)
            view_index.append(dict(view_id=folder.name, family_id=family['family_id'], variant=variant,
                                   tier=family['tier'], split=family['split'], image_sha256=pixel_hash))
        claimed = set()
        for variant, (record, independent) in loaded.items():
            reached = Counter()
            for candidate in candidates(record, config):
                if candidate.key in claimed:
                    continue
                claimed.add(candidate.key)
                row, cause = validate(candidate, record, independent, config)
                if row and reached[candidate.task] >= TARGETS_PER_VIEW[candidate.task]:
                    cause, row = 'S:selection_cap', None
                if cause:
                    rejects.append(dict(view_id=record['recipe']['view_id'], family_id=family['family_id'],
                                        question_type=candidate.task, recipe_key=candidate.key, reason=cause,
                                        tier=family['tier'], split=family['split']))
                else:
                    q.append(row)
                    reached[candidate.task] += 1
        if len(loaded) < 2:
            continue
        a, ia = loaded['base']
        b, ib = loaded['intervention']
        dp = config['min_depth_gap_m']
        ca, cb = pair_candidate(a, dp), pair_candidate(b, dp)
        qa, reason_a = validate(ca, a, ia, config)
        qb, reason_b = validate(cb, b, ib, config, paired_order=qa['answer_options'] if qa else None)
        pair, reason = verify_pair(a, b, qa, qb)
        if pair:
            pairs.append(pair)
            q.extend((qa,qb))
        else:
            pair_rejects.append(dict(family_id=family['family_id'], kind=family['intervention'],
                                     reason=reason, base_reason=reason_a, intervention_reason=reason_b))
            for question, variant, reason_q in ((qa,'base',reason_a),(qb,'intervention',reason_b)):
                record = loaded[variant][0]
                rejects.append(dict(view_id=record['recipe']['view_id'], family_id=family['family_id'],
                                    question_type='Q2', recipe_key=['counterfactual_depth'],
                                    reason=reason_q or 'S:pair_rejected', tier=family['tier'], split=family['split']))
        for record, independent in loaded.values():
            summarize_shortcuts(record, counters, counters_by_view)

    q.sort(key=lambda row: row['question_id'])
    if len({row['question_id'] for row in q}) != len(q):
        raise ValueError('Duplicate public IDs')
    if any(len(set(row['split'] for row in items)) != 1 for _,items in
           groupby(sorted(view_index, key=lambda r:r['family_id']),key=lambda r:r['family_id'])):
        raise ValueError('Cross-split family')
    records = {'questions':q, 'pairs':pairs, 'rejections':rejects,
               'pair_rejections':pair_rejects, 'views_index':view_index, 'shortcut_flags':counters}
    for name, rows in records.items():
        write_rows(private / f'{name}.jsonl', rows)
    for split in ('development','validation','test'):
        write_rows(public / f'{split}.jsonl', (public_row(row) for row in q if row['split'] == split))
    stats = summarize(root, run, q, recipes, pairs, rejects, view_index, pair_rejects, counters, counters_by_view)
    stats['compile_wall_seconds'] = perf_counter() - start
    write_json(root / 'reliability.json', stats)
    freeze(root, run, view_index, q)
    return stats


def summarize_shortcuts(record, counters, cache):
    a, b = record['objects'][:2]
    if a['median_visible_depth'] is None or b['median_visible_depth'] is None:
        return
    near, far = sorted((a,b), key=lambda o:o['median_visible_depth'])
    row = dict(view_id=record['recipe']['view_id'], tier=record['recipe']['tier'],
               split=record['recipe']['split'], nearer_has_smaller_area=near['visible_pixels'] < far['visible_pixels'],
               nearer_is_higher=near['projected_center'][1] < far['projected_center'][1],
               same_category=near['category'] == far['category'],
               unusual_camera=abs(record['recipe']['camera']['yaw']) >= .35
               or record['recipe']['camera']['elevation'] >= .58,
               distractor_added=record['recipe']['variant']=='intervention'
                   and record['recipe']['intervention']=='distractor_addition',
               high_complexity=record['recipe']['tier']=='C')
    counters.append(row)
    cache[row['view_id']] = (a,b,row)


def summarize(root, run, q, recipes, pairs, rejects, views, pair_rejects, flags, by_view):
    def counts(rows, field):
        return dict(Counter(row[field] for row in rows))

    geometry, diag, seconds, per_tier = [], [], [], defaultdict(list)
    render_data = []
    for entry in views:
        v = read_json(root / 'private_truth/views' / entry['view_id'] / 'view.json')
        geometry.append(v['verification'])
        diag.extend(x[0] for x in v['diagnostics'])
        seconds.append(v['render']['seconds'])
        render_data.append(v)
        per_tier[entry['tier']].append(v)
    combined = defaultdict(Counter)
    distributions = defaultdict(Counter)
    for row in q:
        combined[row['tier']][row['question_type']] += 1
        if row['answer_type'] == 'multiple_choice':
            distributions[row['question_type']][row['answer_options'].index(row['answer'])] += 1
    pair_q = {r['question_id']:r for r in q if r['counterfactual_group_id']}
    benchmark_pairs = [pair for pair in pairs if pair['split']=='test']
    dev = Counter()
    for pair in pairs:
        if pair['split'] != 'development':
            continue
        for qid in pair['questions']:
            question = pair_q[qid]
            if question['view_id'] in by_view:
                for entry in by_view[question['view_id']][:2]:
                    dev[(entry['category'], question['answer'].startswith(entry['color']+' '))] += 1
    heuristic = Counter()
    category_reversals = 0
    for pair in benchmark_pairs:
        for qid in pair['questions']:
            question = pair_q[qid]
            a,b,_ = by_view[question['view_id']]
            def label(o):
                return f"{o['color']} {o['category']}"
            category_scores = {i: (dev[(i,True)] + 1) / (dev[(i,True)] + dev[(i,False)] + 2)
                               for i in (a['category'],b['category'])}
            area = max((a,b),key=lambda o:o['visible_pixels'])
            lower = max((a,b),key=lambda o:o['projected_center'][1])
            cat = max((a,b),key=lambda o:category_scores[o['category']])
            heuristic.update({'answers':1, 'oracle_mask_area_correct':int(label(area)==question['answer']),
                              'oracle_projected_y_correct':int(label(lower)==question['answer']),
                              'oracle_category_prior_correct':int(label(cat)==question['answer'])})
            if label(cat)!=question['answer'] and category_scores[a['category']]!=category_scores[b['category']]:
                category_reversals += 1

    counts_by_tier = {tier:dict(views=len(rows), geometry_pass=sum(not r['verification']['errors'] for r in rows),
                                scene_diagnostics=sum(bool(r['diagnostics']) for r in rows),
                                attempted_questions=sum(x['tier']==tier for x in q+rejects),
                                rejected_reasons=counts([x for x in rejects if x['tier']==tier],'reason'))
                      for tier,rows in per_tier.items()}
    return dict(
        families=len(recipes), rendered_families=len({v['family_id'] for v in views}),
        rendered_images=len(views), expected_images=2*len(recipes), questions=len(q), attempted=len(q)+len(rejects),
        rejections=counts(rejects,'reason'), questions_by_type=counts(q,'question_type'),
        questions_by_tier={tier:dict(rows) for tier,rows in combined.items()}, views_by_tier=counts(views,'tier'),
        families_by_split=counts(recipes,'split'), questions_by_split=counts(q,'split'),
        render_verification_pass=sum(not g['errors'] for g in geometry),
        geometry_errors=dict(Counter(x for g in geometry for x in g['errors'])),
        verification_rays=sum(g['rays'] for g in geometry),
        max_ray_depth_error_m=max((g['max_depth_error_m'] for g in geometry),default=0.),
        max_projection_error_px=max((g['max_projection_error_px'] for g in geometry),default=0.),
        cycles_interior_pixels=sum(r['cycles_pass']['interior_pixels'] for r in render_data),
        cycles_matching_ids=sum(r['cycles_pass']['matching_ids'] for r in render_data),
        cycles_worst_axial_p95_m=max((r['cycles_pass']['z_p95_vs_axial_m'] or 0. for r in render_data),default=0.),
        scene_diagnostics=dict(Counter(diag)), verification_by_tier=counts_by_tier,
        option_index_counts={key:dict(val) for key,val in distributions.items()},
        accepted_after_validations=len(q), rejected_after_validations=sum(r['reason'].startswith('S:') for r in rejects),
        counterfactual_pairs=len(pairs), counterfactual_candidates=len(pairs)+len(pair_rejects),
        pairs_by_split=counts(pairs,'split'), pairs_by_intervention=counts(pairs,'intervention'),
        answer_changing_pairs=sum(pair['answer_changed'] for pair in pairs),
        answer_preserving_pairs=sum(not pair['answer_changed'] for pair in pairs),
        pair_rejections=counts(pair_rejects,'reason'),
        shortcut_subsets={key:sum(row[key] for row in flags) for key in (
            'nearer_has_smaller_area','nearer_is_higher','same_category','unusual_camera','distractor_added','high_complexity')},
        oracle_heuristics=dict(heuristic), unequal_development_prior_reversals=category_reversals,
        renderer=run['renderer'], render_median_seconds=float(np.median(seconds)) if seconds else 0.,
        render_sum_worker_seconds=sum(seconds), peak_worker_rss_kib=max(
            (v['render']['peak_rss_kib'] for v in render_data),default=0))

def freeze(root, run, views, q):
    from examiner.storage import write_bytes

    private = root / 'private_truth'
    lock_path = private / 'freeze.json'
    nonce_path = private / 'answer_commitment_nonce'
    if not nonce_path.exists():
        from secrets import token_hex
        write_bytes(nonce_path, token_hex(32).encode())
    secret = nonce_path.read_text()
    test = [row for row in q if row['split']=='test']
    payload = dict(
        schema=SCHEMA_VERSION, generator_signature=run['revision'], config=run['config'],
        test_view_ids=sorted(row['view_id'] for row in views if row['split']=='test'),
        test_question_ids=[row['question_id'] for row in test],
        test_answer_commitment=digest([secret, [(r['question_id'],r['answer']) for r in test]]),
        public_files={s: sha256(root / 'public_questions' / f'{s}.jsonl') for s in ('development','validation','test')},
        pixel_manifest=digest(sorted((row['view_id'],row['image_sha256']) for row in views)),
        metrics_protocol='V0.1 paired scene-family bootstrap; primary all-request accuracy',
        baseline_protocol='Course RGB pipeline with a uniform category prior',
    )
    if lock_path.exists() and read_json(lock_path) != payload:
        raise ValueError('Frozen dataset differs from previous compile. Use a new release directory.')
    write_json(lock_path, payload)
    public_seal = {k:v for k,v in payload.items() if k not in ('test_view_ids','test_question_ids')}
    write_json(root / 'seal.json', public_seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    if args.allow_incomplete and not read_json(args.root/'private_truth/run.json')['pilot']:
        parser.error('Only pilot releases may be compiled while incomplete')
    result = compile_dataset(args.root,allow_incomplete=args.allow_incomplete)
    print({k:result[k] for k in ('rendered_images','questions','counterfactual_pairs','render_verification_pass')})


if __name__ == '__main__':
    main()
