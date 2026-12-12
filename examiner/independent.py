"""Scalar question evaluator reading rendered pixels and world vertices directly."""
from math import hypot, sqrt
from statistics import median

import numpy as np


class IndependentScene:
    def __init__(self, record, buffers, meshes):
        self.labels = {o['id']: (o['category'], o['color']) for o in record['recipe']['objects']}
        self.centers, self.z, self.world, self.blocks = {}, {}, {}, {}
        self.ids = buffers['instance']
        self.width = self.ids.shape[1]
        for index, item in enumerate(record['recipe']['objects']):
            i = item['id']
            hit = self.ids == i
            r, c = np.nonzero(hit)
            if r.size:
                self.centers[i] = ((int(c.min()) + int(c.max()) + 1) * .5,
                                   (int(r.min()) + int(r.max()) + 1) * .5)
                self.z[i] = median(buffers['depth'][hit].astype('d').tolist())
            face_vertices = meshes['triangles'][meshes['triangle_ids'] == i].ravel()
            v = meshes['vertices'][np.unique(face_vertices)]
            self.world[i] = tuple((float(min(col)) + float(max(col))) / 2 for col in v.T)
            cover = buffers['amodal'][index]
            self.blocks[i] = {int(j) for j in np.unique(self.ids[cover]) if j not in (0, i)}

    def answer(self, tree):
        if not isinstance(tree, dict):
            return tree
        op = tree['op']
        args = [self.answer(a) for a in tree['args']]
        if op == 'select_objects':
            return sorted(self.labels)
        if op in ('filter_category', 'filter_color', 'filter_attribute'):
            index = (0 if op == 'filter_category' else 1) if len(args) == 2 else ('category', 'color').index(args[1])
            return [i for i in args[0] if self.labels[i][index] == args[-1]]
        if op == 'visible':
            return [i for i in args[0] if i in self.centers]
        if op == 'unique':
            [i] = args[0]
            return i
        if op == 'singleton':
            return [args[0]]
        if op == 'union':
            return list(dict.fromkeys(args[0] + args[1]))
        if op == 'intersection':
            return [x for x in args[0] if x in args[1]]
        if op == 'count':
            return len(args[0])
        if op == 'compare':
            a, b, kind = args
            return {'eq': a == b, 'lt': a < b, 'gt': a > b}[kind]
        if op in ('left_of', 'right_of', 'above', 'below', 'nearer', 'farther'):
            return [i for i in args[0] if self.relation(i, args[1], op)]
        if op in ('screen_compare', 'depth_compare'):
            a, b, rel = args
            return a if self.relation(a, b, rel) else b
        if op == 'sort_by_depth':
            group, direction = args
            return sorted(group, key=self.z.__getitem__, reverse=direction == 'far_to_near')
        if op == 'choose_extreme':
            items, side = args
            return items[0] if side == 'first' else items[-1]
        if op == 'image_half':
            group, side = args
            if side == 'left':
                return [i for i in group if 2 * self.centers[i][0] < self.width]
            return [i for i in group if 2 * self.centers[i][0] >= self.width]
        if op == 'distance_compare':
            a, b, anchor, space = args
            if space == 'image':
                ax, ay = self.centers[anchor]
                xa, ya = self.centers[a]
                xb, yb = self.centers[b]
                return a if hypot(xa - ax, ya - ay) < hypot(xb - ax, yb - ay) else b
            aa = sqrt(sum((x - y)**2 for x, y in zip(self.world[a], self.world[anchor])))
            bb = sqrt(sum((x - y)**2 for x, y in zip(self.world[b], self.world[anchor])))
            return a if aa < bb else b
        if op == 'occlusion_relation':
            group, front = args
            return [i for i in group if front in self.blocks[i]]
        raise ValueError(op)

    def relation(self, a, b, rel):
        if rel == 'nearer':
            return self.z[a] < self.z[b]
        if rel == 'farther':
            return self.z[a] > self.z[b]
        if rel == 'left_of':
            return self.centers[a][0] < self.centers[b][0]
        if rel == 'right_of':
            return self.centers[a][0] > self.centers[b][0]
        if rel == 'above':
            return self.centers[a][1] < self.centers[b][1]
        if rel == 'below':
            return self.centers[a][1] > self.centers[b][1]
        raise ValueError(rel)
