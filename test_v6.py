import unittest
import json
import numpy as np
import cv2 as cv
from v6_phase import spatial,field_of_view
from v6_challenge import freeze
from v61 import analyze
from v6_cache import CACHE,OUT


class Tests(unittest.TestCase):
    def test_60fps(self):
        points=np.array([[25,25],[33,25],[41,25],[25,33]],dtype='f')
        x=np.random.default_rng(7).normal(size=(360,4,2)).astype('f')
        y,_=spatial(x,points,(45,80),.95)
        self.assertEqual(y.shape,x.shape)
        np.testing.assert_allclose(y[:120],spatial(x[:120],points,(45,80),.95)[0],atol=.0001)

    def test_border(self):
        frame=np.zeros((15,180,320),np.uint8)
        frame[:,:,40:280]=100
        v=field_of_view(frame,(45,80))
        self.assertFalse(v[:,10].any())
        self.assertTrue(v[20,30])
        self.assertFalse(v[:,70].any())

    @unittest.skipUnless((CACHE/'B05.npz').exists(),'requires local V6 motion caches and reference outputs')
    def test_cached(self):
        freeze()
        cv.setNumThreads(2)
        for name,rate in [('B05',None),('A00',None),('C03',None),('B07',108),('B00',60)]:
            with np.load(CACHE/(name+'.npz')) as source:
                result=analyze(dict(source),np.float32([3,3]),rate)
            method='fusion_reference'+str(rate) if rate else 'fusion_blind'
            saved=json.loads((OUT/name/(method+'.json')).read_text(encoding='utf8'))
            self.assertEqual(result['spots'],saved['spots'])
            self.assertEqual(result['status'],saved['status'])

    @unittest.skipUnless((OUT/'comparison.mp4').exists(),'requires locally rendered V6 videos')
    def test_decoded_video(self):
        for name,count in [('comparison',600),('fusion',750)]:
            cap=cv.VideoCapture(str(OUT/(name+'.mp4')))
            self.assertEqual((cap.get(3),cap.get(4),cap.get(5)),(1920,1080,25))
            self.assertTrue(all(cap.grab() for _ in range(count)))
            self.assertFalse(cap.grab())
            cap.release()
