"""Regression tests for V4 quality gates and study provenance."""
import hashlib
import json
import unittest
from itertools import combinations
import cv2 as cv
import numpy as np
from hybrid import Hybrid,mask_grid,refine,analyze
from v4_controls import stress
from v4_run import HERE,ROOT,BASE


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(3)
        cls.engine=Hybrid()
        images,cls.target=stress(1318,78,.55)
        cls.gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in images]
        cls.raw=cls.engine.fields(cls.gray)
        cls.scores=cls.engine.masks(images)

    def test_stress_recovery(self):
        result,sec,_=analyze(self.gray,*refine(self.raw,self.scores))
        self.assertEqual((sec,result.status,len(result.spots)),(6,'candidate',1))
        self.assertLess(np.linalg.norm(result.spots[0].xy[60]-self.target),20)
        self.assertLessEqual(abs(result.spots[0].bpm-78),6)

    def test_camera_without_pulse(self):
        images,_=stress(1318,78,0)
        gray=[cv.cvtColor(f,6) for f in images]
        r,sec,_=analyze(gray,*refine(self.engine.fields(gray),self.engine.masks(images)))
        self.assertEqual((sec,r.status,len(r.spots)),(6,'quiet',0))

    def test_exclusion(self):
        r,t,d=analyze(self.gray,*refine(self.raw,np.full_like(self.scores,255)))
        self.assertEqual((t,len(r.spots),d['masked_fraction']),(0,0,1.))
        scores=np.zeros((5,144,256),np.uint8)
        scores[2]=140
        self.assertFalse(mask_grid(scores,(80,45)).any())
        scores[2]=246
        self.assertTrue(mask_grid(scores,(80,45))[2].all())

    def test_lost_tracking(self):
        fields,masks=refine(self.raw,self.scores)
        fields[1]=0
        self.assertEqual(analyze(self.gray,fields,masks)[1],4)
        fields[59]=0
        self.assertEqual(analyze(self.gray,fields,masks)[1],0)
        self.assertEqual(analyze([self.gray[0]]*120,fields,masks)[0].status,'frozen')

    def test_disjoint(self):
        manifest=json.loads((BASE/'split.json').read_text())
        ids=[{name.split('/')[3] for name in files} for files in manifest.values()]
        ids.append({p.parent.name[:11] for p in (HERE/'fusion_results').glob('*/metrics.json')})
        for a,b in combinations(ids,2):
            self.assertFalse(a&b)

    def test_baselines(self):
        original=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
        protocol=json.loads((ROOT/'protocol_bundled.json').read_text(encoding='utf8'))
        for name,digest in protocol['sha256'].items():
            self.assertEqual(hashlib.sha256((HERE/name).read_bytes()).hexdigest(),digest,name)
        # Also prove that reverting only the model directory restores the full original manifest.
        source=(HERE/'vip_frames.py').read_bytes()
        bundled=b"MODEL = HERE/'VIP20K_seg_V2'"
        self.assertEqual(source.count(bundled),1)
        old=source.replace(bundled,b"MODEL = HERE.parent/'VIP20K_seg_V2'")
        protocol['sha256']['vip_frames.py']=hashlib.sha256(old).hexdigest()
        self.assertEqual(protocol,original)


if __name__=='__main__':
    unittest.main()
