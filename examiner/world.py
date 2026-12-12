"""Reproducible, reference-free scene recipes. All dimensions are meters."""
import hashlib
import json
import math
import random

PALETTE = {
    'red': (.63, .026, .029), 'blue': (.022, .15, .68), 'green': (.028, .42, .075),
    'yellow': (.82, .61, .021), 'purple': (.34, .066, .50), 'orange': (.80, .19, .018),
    'pink': (.78, .22, .39), 'teal': (.022, .42, .43),
}
CATEGORIES = {
    'A': ['sphere', 'cube', 'cylinder', 'cone'],
    'B': ['cup', 'bottle', 'book', 'lamp', 'plant', 'box', 'monitor', 'chair'],
    'C': ['book', 'cup', 'monitor', 'plant', 'lamp', 'box', 'bottle', 'chair'],
}
INTERVENTIONS = [
    'depth_swap', 'size_change', 'depth_swap', 'camera_tilt', 'depth_swap',
    'color_change', 'depth_swap', 'camera_viewpoint', 'depth_swap', 'material_change',
    'depth_swap', 'identity_swap', 'depth_swap', 'distractor_addition', 'depth_swap',
    'partial_occlusion',
]
# The book and bottle are recolored, mesh-simplified CC0 models.
ASSET_IDS = {'book': 'binder_notebook', 'bottle': 'bleach_bottle'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def families(config, master, *, pilot=False):
    order = [(tier, index) for tier, n in config['families'].items() for index in range(n)]
    if pilot:
        order = [(tier, index) for tier in config['families'] for index in range(2)]
    indices = list(range(len(order)))
    random.Random(master ^ 0x16625).shuffle(indices)
    splits = config['split_families']
    names = ['development'] * splits['development'] + ['validation'] * splits['validation']
    names += ['test'] * splits['test']
    if pilot:
        names = ['development'] * len(order)
    if len(names) != len(order):
        raise ValueError('Split sizes must match requested family count')
    for rank, (tier, index) in enumerate(order):
        seed = int(digest([master, tier, index])[:15], 16)
        yield make_family(tier, index, seed, names[indices[rank]])


def make_family(tier, index, seed, split):
    rng = random.Random(seed)
    family = digest(['family', seed])[:20]
    complexity = {'A': 'low', 'B': 'medium', 'C': 'high'}[tier]
    domain = rng.choice(['workstation', 'shared desk', 'home study', 'kitchen island']) if tier == 'C' else 'studio'
    yaw = rng.uniform(-.28, .28)
    elevation = rng.uniform(.36, .56) if tier != 'A' else rng.uniform(.27, .53)
    distance = rng.uniform(7.55, 8.45)
    arrangement = rng.choice([-1, 1])
    angle = rng.uniform(-.26, .26)
    # Two columns and near/middle/far bands with independent jitter. One column
    # sometimes comes into partial overlap in projection. All solid footprints
    # within each family must have disjoint conservative world bounds.
    slots = [(-1.28, -1.40), (1.21, 1.41), (1.29, -1.24), (-1.30, 1.27),
             (0.0, .27), (2.13, .26), (-2.13, .18)]
    n = rng.choice((5, 6)) if tier == 'A' else rng.choice((6, 7))
    colors = rng.sample(list(PALETTE), n)
    kinds = CATEGORIES[tier][:]
    rng.shuffle(kinds)
    if tier == 'A':
        kinds += rng.choices(kinds, k=3)
    if tier == 'C' and domain == 'kitchen island':
        kinds = ['cup', 'bottle', 'box', 'plant', 'book', 'lamp', 'chair', 'monitor']
        kinds = rng.sample(kinds, len(kinds))
    if index % 5 == 0:
        kinds[1] = kinds[0]

    if tier == 'C':
        top = .76
        support = dict(top=top, size=[6.1, 4.55, .18])
    else:
        top = 0.0
        support = dict(top=top, size=[16., 16., .18])
    objects = []
    for i, (x, y) in enumerate(slots[:n]):
        x *= arrangement
        x += rng.uniform(-.20, .20)
        y += rng.uniform(-.25, .25)
        xy = [x * math.cos(angle) - y * math.sin(angle),
              x * math.sin(angle) + y * math.cos(angle)]
        size = rng.uniform(.55, .82) if i != 4 else rng.uniform(.48, .61)
        if index % 4 == 0 and i < 2:
            size = .53 if i == 0 else .91
        objects.append(dict(
            id=i+1, category=kinds[i], color=colors[i], xy=xy, size=size,
            asset_id=ASSET_IDS.get(kinds[i], f'procedural:{kinds[i]}'),
            yaw=rng.uniform(-.42, .42), roughness=.66,
        ))
    kind = INTERVENTIONS[index % len(INTERVENTIONS)]
    return dict(
        family_id=family, split=split, generation_seed=seed, tier=tier, complexity=complexity,
        domain=domain, camera=dict(yaw=yaw, elevation=elevation, distance=distance),
        light=[-3.0, -4.5, 7.0, rng.uniform(870, 1050)],
        objects=objects, support=support, intervention=kind,
        layout_digest=digest([[o['xy'], o['size'], o['yaw']] for o in objects]),
    )


def view_recipe(family, variant):
    from copy import deepcopy
    data = deepcopy(family)
    data['variant'] = variant
    data['view_id'] = digest([family['family_id'], variant, 'image'])[:22]
    if variant == 'base':
        return data
    objects = data['objects']
    a, b, d = objects[0], objects[1], objects[4]
    match data['intervention']:
        case 'depth_swap':
            a['xy'], b['xy'] = b['xy'], a['xy']
        case 'size_change':
            a['size'] *= 1.29
        case 'camera_tilt':
            data['camera']['elevation'] += .13
        case 'camera_viewpoint':
            data['camera']['yaw'] += .27
        case 'color_change':
            d['color'] = sorted(set(PALETTE) - {o['color'] for o in objects})[0]
        case 'material_change':
            a['roughness'] = .22
        case 'identity_swap':
            d['category'] = 'cone' if d['category'] != 'cone' else 'cube'
            d['asset_id'] = f"procedural:{d['category']}"
        case 'distractor_addition':
            color = sorted(set(PALETTE) - {o['color'] for o in objects})[0]
            objects.append(dict(id=8, category='box', asset_id='procedural:box',
                                color=color, xy=[.36, -1.47], size=.50, yaw=0, roughness=.66))
        case 'partial_occlusion':
            direction = 1 if a['xy'][0] < 0 else -1
            d['xy'] = [a['xy'][0] + .49 * direction, a['xy'][1] - .81]
            d['size'] = .60
        case _:
            raise ValueError(data['intervention'])
    return data
