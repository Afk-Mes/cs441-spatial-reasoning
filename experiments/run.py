"""Local replay. The RGB encoder and public answerer never receive scene records."""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from examiner.scoring import grade
from joint.conditions import encode, POLICIES
from joint.curriculum import curriculum
from joint.learn import fit
from joint.rgb import extract
from joint.solver import solve
from stm.io import digest, read_json, read_jsonl, save_json
from .statistical_analysis import paired


def validate(root):
    seal = read_json(root/'seal.json')
    report = read_json(root/'reliability.json')
    expected = report['expected_images']
    if report['render_verification_pass'] != expected:
        raise ValueError('Incomplete or invalid render batch')
    for split, checksum in seal['public_files'].items():
        if digest(root/'public_questions'/(split+'.jsonl')) != checksum:
            raise ValueError('Public manifest changed')
    assignments = {}
    index = read_jsonl(root/'private_truth/views_index.jsonl')
    for view in index:
        family, split = view['family_id'], view['split']
        if assignments.setdefault(family, split) != split:
            raise ValueError('Family crosses splits')
        if digest(root/'public_questions/images'/(view['view_id']+'.png')) != view['image_sha256']:
            raise ValueError('Image changed')
    if (len({v['image_sha256'] for v in index}) != expected
            or Counter(assignments.values()) != seal['config']['split_families']
            or set(Counter(v['family_id'] for v in index).values()) != {2}):
        raise ValueError('Invalid family or image census')


def predict(public, features, model, methods):
    rows = read_jsonl(public/'test.jsonl')
    if not rows or len({r['question_id'] for r in rows}) != len(rows):
        raise ValueError('Missing or duplicate request IDs')
    for r in rows:
        if (set(r) != {'question_id','image','answer_schema','question_text'}
                or set(r['answer_schema']) != {'type','options'}):
            raise ValueError('Non-public fields in input')
    outputs = {}
    for key in methods:
        wire = {}
        for image in sorted({r['image'] for r in rows}):
            obs = read_json(features/(Path(image).stem+'.json'))['doc']['objects']
            tokens = [] if key == 'prior' else encode(obs, model, key)
            wire[image] = json.dumps(tokens, separators=(',',':'), allow_nan=False)
        preds = {}
        for row in rows:
            schema = row['answer_schema']
            options = schema['options']
            if key == 'prior':
                ans = options if schema['type']=='ordered_list' else options[0] if options else 0
            else:
                ans = solve(row['question_text'], schema, json.loads(wire[row['image']]))
            preds[row['question_id']] = {'parsed_answer': ans}
        outputs[key] = preds
    return outputs


def score(private, outputs):
    questions = [q for q in read_jsonl(private/'questions.jsonl') if q['split']=='test']
    families = sorted({q['scene_family_id'] for q in questions})
    f = np.array([families.index(q['scene_family_id']) for q in questions])
    totals = np.bincount(f)
    result, hits = {}, {}
    for key, predictions in outputs.items():
        grades = [grade(q, predictions.get(q['question_id'])) for q in questions]
        h = np.array([g['correct'] for g in grades], int)
        hits[key] = h
        tasks = [q['question_type'] for q in questions]
        result[key] = dict(correct=int(h.sum()), total=len(h),
                           statuses=dict(Counter(g['status'] for g in grades)),
                           by_task={t:[int(h[np.array(tasks)==t].sum()),tasks.count(t)]
                                    for t in sorted(set(tasks))})
    delta, ci = paired(totals, *[np.bincount(f, weights=hits[key]) for key in ('U','B2')])
    return dict(methods=result, evaluated_families=len(families),
                corrected=int((hits['B2']>hits['U']).sum()),
                damaged=int((hits['B2']<hits['U']).sum()), delta=delta, ci=ci)


def main(mode):
    root = Path('var')/mode
    validate(root)
    extract(root)
    stats = fit(root, curriculum if mode == 'study' else None)
    path = root/'training/models.joblib'
    if digest(path) != stats['checkpoint']:
        raise ValueError('Local checkpoint changed')
    methods = ['prior'] + [m for m in POLICIES if mode=='study' or not m.startswith(('random','fixed','adaptive'))]
    predictions = predict(root/'public_questions',root/'features',joblib.load(path),methods)
    report = score(root/'private_truth',predictions)
    report.update(mode=mode, model_sha256=stats['checkpoint'])
    save_json(root/'metrics.json',report)
    print(mode.upper(), 'fresh data', stats['train'], 'matched training instances')
    for key, row in report['methods'].items():
        a,b = row['correct'],row['total']
        print(f"{key:12} {a:4}/{b}  {a/b:7.2%}  " + '#' * round(32*a/b))
    print('B2 minus U', report['delta'], 'paired interval', report['ci'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('pilot','study'))
    main(parser.parse_args().mode)
