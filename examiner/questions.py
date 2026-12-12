"""Compile fixed language templates and reject semantically unsafe candidates."""
from dataclasses import dataclass
from itertools import combinations
from math import dist
import random

from examiner.dsl import Object, evaluate, image_center, infer, node, reference, select
from examiner.world import digest

GENERATOR_VERSION = '0.1.0'
DEPTH_NOTE = ' Judge by the typical depth of each visible surface.'
SCREEN_NOTE = ' Use the center of each visible silhouette in the image.'


@dataclass(frozen=True)
class Candidate:
    task: str
    key: tuple
    text: str
    program: dict
    referenced: tuple
    options: tuple
    margin: float
    threshold: float
    track: str = 'rgb'


def caption(obj):
    return f"{obj['color']} {obj['category']}"


def choice(key, task, prompt, a, b, program, margin, threshold, *, options=None, extra=(), track='rgb'):
    return Candidate(task, key, prompt, program, (a, b, *extra), options or (a, b), margin, threshold, track)


def margin_depth(a, b):
    x, y = a['median_visible_depth'], b['median_visible_depth']
    return abs(x-y) if x is not None and y is not None else 0.


def center(obj):
    return image_center(obj) if obj['visible_bbox'] else (-1000., -1000.)


def separation(a, b, axis):
    return abs(center(a)[axis] - center(b)[axis])


def pair_candidate(record, threshold):
    a, b = record['objects'][:2]
    prompt = f"Which is closer to the camera, the {caption(a)} or the {caption(b)}?{DEPTH_NOTE}"
    return choice(('counterfactual_depth',), 'Q2', prompt, a, b,
                  node('depth_compare', reference(a), reference(b), 'nearer'), margin_depth(a,b), threshold)


def candidates(record, config):
    objs = record['objects']
    sp, dp = config['min_screen_gap_px'], config['min_depth_gap_m']
    # Disjoint candidate tuples across variants. A pair-specific item is added separately.
    base = record['recipe']['variant'] == 'base'
    same_family = record['recipe']['family_id']
    rng = random.Random(int(digest([same_family, 'templates'])[:14], 16))
    pool = list(combinations(range(6), 2))
    rng.shuffle(pool)
    pairs = [(objs[a], objs[b]) for i, (a, b) in enumerate(pool)
             if i % 2 == (0 if base else 1) and a < len(objs) and b < len(objs)]
    for a, b in pairs[:5]:
        axis = (a['id'] + b['id']) % 2
        rel, text = ('left_of', 'farther left') if axis == 0 else ('above', 'higher')
        yield choice(('image_order', axis, a['id'], b['id']), 'Q1',
                     f"Which appears {text} in the image, the {caption(a)} or the {caption(b)}?{SCREEN_NOTE}",
                     a, b, node('screen_compare', reference(a), reference(b), rel), separation(a,b,axis), sp)
        if {a['id'],b['id']} != {1,2}:
            yield choice(('depth_order', a['id'], b['id']), 'Q2',
                         f"Which is farther from the camera, the {caption(a)} or the {caption(b)}?{DEPTH_NOTE}",
                         a, b, node('depth_compare', reference(a), reference(b), 'farther'), margin_depth(a,b), dp)

    groups = [(objs[a], objs[b], objs[c]) for a,b,c in
              ([(0, 1, 4), (0, 2, 3), (1, 2, 4), (0, 1, 2)] if base
               else [(0, 1, 3), (0, 3, 4), (1, 2, 3), (2, 3, 4)])]
    for index, group in enumerate(groups):
        a, b, ref = group
        ra, rb, rr = map(reference, group)
        keys = tuple(o['id'] for o in group)
        depth = sorted(o['median_visible_depth'] for o in group if o['median_visible_depth'] is not None)
        gap = min((v-u for u,v in zip(depth, depth[1:])), default=0.) if len(depth) == 3 else 0.
        sorted_prog = node('sort_by_depth', select([ra, rb, rr]), 'near_to_far')
        items = ', '.join(caption(o) for o in group)
        if index < 2:
            yield Candidate('Q3', ('sort', *keys),
                            f"Order these objects from nearest to farthest from the camera. {items}.{DEPTH_NOTE}",
                            sorted_prog, group, group, gap, dp)
        else:
            endpoint = 'last' if index % 2 else 'first'
            end_text = 'farthest into the background' if endpoint == 'last' else 'closest in the foreground'
            yield Candidate('Q4', ('extreme', *keys),
                            f"Among the {items}, which is {end_text}?{DEPTH_NOTE}",
                            node('choose_extreme', sorted_prog, endpoint), group, group, gap, dp)
        target_range = select([ra, rb])
        side = 'left_of' if index % 2 == 0 else 'right_of'
        side_text = side.replace('_', ' ')
        side_margin = min(separation(a,ref,0), separation(b,ref,0))
        problem = f"Which of the two candidates is {side_text} the {caption(ref)}?{SCREEN_NOTE}"
        yield choice(('reference', side, *keys), 'Q5', problem, a, b,
                     node('unique', node(side, target_range, rr)), side_margin, sp, extra=(ref,))
        if index < 2:
            multi = node('intersection', node(side, target_range, rr), node('nearer', target_range, rr))
            prompt = (f"How many of the {caption(a)} and {caption(b)} are both {side_text} the {caption(ref)} "
                      f"and nearer to the camera than that reference?{SCREEN_NOTE}{DEPTH_NOTE}")
            normalized = min(side_margin/sp, margin_depth(a,ref)/dp, margin_depth(b,ref)/dp)
            yield Candidate('Q6', ('conjunction_count', side, *keys), prompt, node('count', multi),
                            group, (), normalized, 1.)
        # Image-plane distance only. Physical 3D distance requires a calibrated input track.
        dx, dy = dist(center(a), center(ref)), dist(center(b), center(ref))
        question = (f"In the flat image, which object's silhouette center is closer to that of the {caption(ref)}, "
                    f"the {caption(a)} or the {caption(b)}?")
        yield choice(('image_distance', *keys), 'Q8', question, a, b,
                     node('distance_compare', ra, rb, rr, 'image'), abs(dx-dy), sp, extra=(ref,))

    all_objects = node('select_objects')
    categories = sorted({o['category'] for o in objs})
    for ix, category in enumerate(categories):
        if ix % 2 != (0 if base else 1):
            continue
        subset = tuple(o for o in objs if o['category'] == category)
        side = 'left' if (ix // 2) % 2 == 0 else 'right'
        midpoint = record['render']['size'] / 2
        text = f"How many objects of category “{category}” have their silhouette centers in the {side} half of the image?"
        filtered = node('filter_category', all_objects, category)
        yield Candidate('Q7', ('half_count', category, side), text,
                        node('count', node('image_half', node('visible', filtered), side)),
                        subset, (), min(abs(center(o)[0]-midpoint) for o in subset), sp)
    for front in objs:
        contenders = [obj for obj in objs if obj is not front]
        # Fixed order for candidates, regardless of the answer. Explicit none is not
        # included; these templates require a single clearly occluded candidate.
        for a, b in combinations(contenders, 2):
            if (a['id'] + b['id'] + front['id']) % 2 != (0 if base else 1):
                continue
            ra, rb, rf = map(reference, (a,b,front))
            overlaps = sorted(o['occluded_by'].get(str(front['id']), 0) for o in (a,b))
            text = f"Which is partially hidden behind the {caption(front)}, the {caption(a)} or the {caption(b)}?"
            yield choice(('occlusion', front['id'], a['id'], b['id']), 'Q9', text, a,b,
                         node('unique', node('occlusion_relation', select([ra,rb]), rf)),
                         overlaps[1] if overlaps[0] == 0 else 0., 18, extra=(front,))


def format_answer(kind, answer, labels):
    if kind == 'object':
        return labels[answer]
    if kind == 'list':
        return [labels[i] for i in answer]
    return answer


def validate(c, record, independent, config, *, paired_order=None):
    if record['verification']['errors']:
        return None, 'V1:geometry'
    inferred = infer(c.program)
    if c.track != 'rgb':
        return None, 'V6:calibrated_input_unavailable'
    fatal = [item[0] for item in record['diagnostics']
             if item[0] not in {'cropped', 'invisible'}]
    if fatal:
        return None, f"V2:{fatal[0]}"
    ids = {o['id'] for o in record['objects']}
    if any(o['id'] not in ids for o in c.referenced):
        return None, 'V2:missing_object'
    for o in c.referenced:
        if o['truncated'] or o['visible_pixels'] < config['min_pixels']:
            return None, 'V3:small_invisible_or_cropped'
        if o['visible_fraction'] < config['min_visibility']:
            return None, 'V3:severely_occluded'
        if min(o['visible_bbox'][2]-o['visible_bbox'][0], o['visible_bbox'][3]-o['visible_bbox'][1]) < 7:
            return None, 'V6:thin_silhouette'
        if sum((o['category'],o['color']) == (x['category'],x['color']) for x in record['objects']) != 1:
            return None, 'V4:non_unique_reference'
    if c.margin < c.threshold:
        return None, 'V5:tie_near_boundary_or_insufficient_overlap'
    try:
        primary = evaluate(c.program, record)
        second = independent.answer(c.program)
    except (TypeError, ValueError, KeyError):
        return None, 'V5:no_unique_answer'
    if isinstance(primary, Object):
        primary = primary.value
    if inferred == 'list':
        primary = list(primary)
    if primary != second:
        return None, 'V1:independent_answer_mismatch'
    labels = {o['id']:caption(o) for o in c.referenced}
    options = [caption(o) for o in c.options]
    if len(set(options)) != len(options):
        return None, 'V5:duplicate_options'
    recipe = record['recipe']
    view = recipe['view_id']
    qid = digest([view, c.key, 'question'])[:22]
    if paired_order is not None:
        options = paired_order
    else:
        random.Random(int(qid[:14],16)).shuffle(options)
    answer = format_answer(inferred, primary, labels)
    answer_type = {'object':'multiple_choice', 'list':'ordered_list'}.get(inferred, inferred)
    if inferred == 'object' and answer not in options:
        return None, 'V5:answer_missing_from_options'
    return dict(
        question_id=qid, scene_family_id=recipe['family_id'], scene_id=view, view_id=view,
        split=recipe['split'], tier=recipe['tier'], complexity=recipe['complexity'],
        question_type=c.task, difficulty='single_step' if c.task in {'Q1','Q2','Q7'} else 'multi_step',
        natural_language_question=c.text, functional_program=c.program,
        referenced_objects=sorted(labels), answer_type=answer_type, answer=answer, answer_options=options,
        geometric_margin=c.margin, answerability_status='RGB_PROXY_PASS',
        verification_status='INDEPENDENT_AGREEMENT', counterfactual_group_id=None,
        generator_version=GENERATOR_VERSION, track=c.track, private_key=c.key,
    ), None
