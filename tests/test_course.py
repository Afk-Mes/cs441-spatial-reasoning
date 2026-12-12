import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from examiner.scoring import grade
from examiner.world import families, view_recipe
from experiments.run import predict, validate
from experiments.statistical_analysis import paired, verify
from joint.conditions import encode
from joint.export import export, match
from joint.learn import classifier, features
from joint.rgb import masks, VOC
from joint.solver import solve
from stm.inference import pool_masks
from stm.io import read_json, save_jsonl
from stm.objects import normalize_inverse_depth


class Course(unittest.TestCase):
    def test_closure(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()):
            verify()
        with open('results/family_counts.csv') as f:
            rows=list(csv.DictReader(f))
        diff, interval = paired(*[[int(r[k]) for r in rows] for k in ('total','U','B2')])
        self.assertAlmostEqual(diff,85/1522)
        np.testing.assert_allclose(interval,[.04084066499400869,.07138002504080002])

    def test_family(self):
        scenes=list(families(read_json('configs/study.json'),441))
        self.assertEqual(len({s['family_id'] for s in scenes}),192)
        for scene in scenes:
            self.assertEqual(view_recipe(scene,'intervention')['split'],scene['split'])

    def test_rgb(self):
        image=Image.new('RGB',(32,42),'red')
        color,mask=next(masks(image))
        self.assertEqual(color,'red')
        x=pool_masks(np.ones((3,2,384)),[mask])
        self.assertEqual(x.shape,(1,384))
        depth=normalize_inverse_depth(np.array([1.,2.,3.]))
        self.assertLess(depth[2],depth[0])

    def test_matching(self):
        obs=[dict(normalized_bbox=[0,0,1,1])]*2
        m,dups=match(obs,[('red','cone',[0,0,1,1],1.)])
        self.assertEqual((len(m),dups),(1,1))
        self.assertEqual(match([],[]),({},0))

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            export(None,'test')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            save_jsonl(p/'test.jsonl',[dict(question_id='q',answer=1)])
            with self.assertRaises(ValueError):
                predict(p,None,None,[])
        self.assertFalse(grade({},None)['correct'])

    def test_fit(self):
        # Deterministic vector fixture, independent of the RGB integration test.
        labels=np.arange(len(VOC))
        x=np.eye(len(VOC),384)
        model,temp=classifier(x,labels,x,labels,73)
        self.assertGreater(temp,0)
        obs=[dict(visual_embedding=x[i],spatial_position=[.5,.4],color='blue',
                  predicted_relative_depth=i) for i in range(2)]
        self.assertEqual(features(obs,'local').shape,(2,418))
        self.assertEqual(features(obs,'global').shape,(2,450))
        result=encode(obs,{'plain':(model,temp)},'B1')
        self.assertEqual(set(result[0][-1])|set(result[1][-1]),set(VOC[:2]))

    def test_question(self):
        tokens=[['red',.1,.6,2,{'cup':.9}],['blue',.7,.3,1,{'box':.9}]]
        self.assertEqual(solve('Which is closer to the camera?',
                               {'options':['red cup','blue box']},tokens),'blue box')
        self.assertEqual(solve('How many objects of category “cup” are on the left?',
                               {'options':[]},tokens),1)

    @unittest.skipUnless(Path('var/pilot/metrics.json').exists(),'Run bash scripts/run.sh pilot first')
    def test_integration(self):
        root=Path('var/pilot')
        validate(root)
        metrics=read_json(root/'metrics.json')
        stats=read_json(root/'training/fit.json')
        self.assertGreater(stats['pairs'],0)
        self.assertEqual(stats['checkpoint'],metrics['model_sha256'])
        n=read_json(root/'reliability.json')['questions_by_split']['test']
        for arm in metrics['methods'].values():
            self.assertEqual(sum(arm['statuses'].values()),n)
            self.assertEqual(arm['total'],n)
        self.assertEqual(metrics['methods']['B2']['correct']-metrics['methods']['U']['correct'],
                         metrics['corrected']-metrics['damaged'])
