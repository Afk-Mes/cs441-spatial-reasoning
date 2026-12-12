"""Typed, JSON-compatible question programs and their evaluator."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Object:
    value: int


SIGNATURES = {
    'select_objects': ((), 'set'),
    'filter_category': (('set', 'text'), 'set'),
    'filter_color': (('set', 'text'), 'set'),
    'filter_attribute': (('set', 'text', 'text'), 'set'),
    'unique': (('set',), 'object'),
    'visible': (('set',), 'set'),
    'left_of': (('set', 'object'), 'set'),
    'right_of': (('set', 'object'), 'set'),
    'above': (('set', 'object'), 'set'),
    'below': (('set', 'object'), 'set'),
    'nearer': (('set', 'object'), 'set'),
    'farther': (('set', 'object'), 'set'),
    'sort_by_depth': (('set', 'text'), 'list'),
    'choose_extreme': (('list', 'text'), 'object'),
    'intersection': (('set', 'set'), 'set'),
    'union': (('set', 'set'), 'set'),
    'count': (('set',), 'integer'),
    'compare': (('integer', 'integer', 'text'), 'boolean'),
    'depth_compare': (('object', 'object', 'text'), 'object'),
    'screen_compare': (('object', 'object', 'text'), 'object'),
    'distance_compare': (('object', 'object', 'object', 'text'), 'object'),
    'occlusion_relation': (('set', 'object'), 'set'),
    'image_half': (('set', 'text'), 'set'),
    'singleton': (('object',), 'set'),
}
ENUMS = {
    ('sort_by_depth', 1): {'near_to_far', 'far_to_near'},
    ('choose_extreme', 1): {'first', 'last'},
    ('depth_compare', 2): {'nearer', 'farther'},
    ('screen_compare', 2): {'left_of', 'right_of', 'above', 'below'},
    ('distance_compare', 3): {'image', 'metric'},
    ('compare', 2): {'lt', 'eq', 'gt'},
    ('image_half', 1): {'left', 'right'},
    ('filter_attribute', 1): {'category', 'color'},
}
RELATIONS = {
    'left_of': (0, 1), 'right_of': (0, -1), 'above': (1, 1), 'below': (1, -1),
    'nearer': (2, 1), 'farther': (2, -1),
}


def node(op, *args):
    return {'op': op, 'args': list(args)}


def infer(program):
    if isinstance(program, str):
        return 'text'
    if type(program) is int:
        return 'integer'
    if not isinstance(program, dict) or program.keys() != {'op', 'args'}:
        raise ValueError('Malformed DSL expression')
    op, args = program['op'], program['args']
    if not isinstance(op, str) or op not in SIGNATURES or not isinstance(args, list):
        raise ValueError('Unknown DSL operation or malformed arguments')
    expected, returns = SIGNATURES[op]
    if tuple(map(infer, args)) != expected:
        raise ValueError(f'Wrong argument types for {op}')
    for i, arg in enumerate(args):
        allowed = ENUMS.get((op, i))
        if allowed is not None and arg not in allowed:
            raise ValueError(f'Invalid value for {op} argument {i}')
    return returns


def reference(obj):
    return node('unique', node('filter_color', node('filter_category', node('select_objects'),
                                                     obj['category']), obj['color']))


def select(refs):
    if not refs:
        raise ValueError('At least one reference required')
    result = node('singleton', refs[0])
    for ref in refs[1:]:
        result = node('union', result, node('singleton', ref))
    return result


def image_center(obj):
    x0, y0, x1, y1 = obj['visible_bbox']
    return ((x0 + x1) / 2., (y0 + y1) / 2.)


def evaluate(program, record):
    infer(program)
    objects = {o['id']: o for o in record['objects']}

    def feature(i, axis):
        obj = objects[i]
        return obj['median_visible_depth'] if axis == 2 else image_center(obj)[axis]

    def related(a, b, rel):
        axis, sign = RELATIONS[rel]
        return sign * (feature(b, axis) - feature(a, axis)) > 0

    def distance(a, b, track):
        if track == 'image':
            return math.dist(image_center(objects[a]), image_center(objects[b]))
        return record['pair_distances'].get(f'{min(a,b)},{max(a,b)}', 0.)

    def run(tree):
        if not isinstance(tree, dict):
            return tree
        op = tree['op']
        args = [run(child) for child in tree['args']]
        match op, args:
            case 'select_objects', []:
                return frozenset(objects)
            case ('filter_category' | 'filter_color'), [group, label]:
                return frozenset(i for i in group if objects[i][op.removeprefix('filter_')] == label)
            case 'filter_attribute', [group, attr, label]:
                return frozenset(i for i in group if objects[i][attr] == label)
            case 'unique', [group]:
                if len(group) != 1:
                    raise ValueError('non_unique_reference')
                return Object(next(iter(group)))
            case 'visible', [group]:
                return frozenset(i for i in group if objects[i]['visible_pixels'] > 0)
            case ('left_of' | 'right_of' | 'above' | 'below' | 'nearer' | 'farther'), [group, ref]:
                return frozenset(i for i in group if related(i, ref.value, op))
            case 'sort_by_depth', [group, direction]:
                return tuple(sorted(group, key=lambda i: (feature(i, 2), i), reverse=direction == 'far_to_near'))
            case 'choose_extreme', [ordered, which]:
                return Object(ordered[0 if which == 'first' else -1])
            case 'singleton', [item]:
                return frozenset([item.value])
            case 'intersection', [a, b]:
                return a & b
            case 'union', [a, b]:
                return a | b
            case 'count', [group]:
                return len(group)
            case 'compare', [a, b, comparator]:
                return {'lt': a < b, 'eq': a == b, 'gt': a > b}[comparator]
            case ('depth_compare' | 'screen_compare'), [a, b, rel]:
                return a if related(a.value, b.value, rel) else b
            case 'distance_compare', [a, b, anchor, track]:
                return a if distance(a.value, anchor.value, track) < distance(b.value, anchor.value, track) else b
            case 'occlusion_relation', [group, front]:
                return frozenset(i for i in group if objects[i]['occluded_by'].get(str(front.value), 0) > 0)
            case 'image_half', [group, side]:
                middle = record['render']['size'] / 2
                return frozenset(i for i in group if (feature(i, 0) < middle) == (side == 'left'))
        raise ValueError(f'Unsupported expression: {op}')

    return run(program)
