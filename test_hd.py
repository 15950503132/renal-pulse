import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from hd_phase import NativePhase,assess,HD
from hd_run import HERE
from hd_video import frames,probe,encode
from wave_phase import bank


class HDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(3)
        cls.native=NativePhase((1920,1080))

    def test_low_resolution(self):
        with self.assertRaisesRegex(ValueError,'1920'):
            probe(HERE/'synthetic/phantom.mp4')

    def test_filters(self):
        p=self.native
        # Compare fast separable convolution with direct 2-D correlation.
        a=np.random.default_rng(350).normal(size=(127,174)).astype('f')
        x=torch.as_tensor(a[None,None],device=p.device)
        actual=p.convolve(x,p.kernels[0])[0].cpu().numpy()
        ref=np.stack([cv.filter2D(a,-1,k[0])[1::3,1::3] for k in bank(12)])
        np.testing.assert_allclose(actual,ref,atol=2e-4)

    def test_translation(self):
        a=cv.GaussianBlur(np.random.default_rng(11).integers(0,256,(1080,1920),np.uint8),(5,5),1)
        b=cv.warpAffine(a,np.float32([[1,0,.75],[0,1,-.5]]),(1920,1080))
        v=self.native.pairs(np.stack([a,b]))[0,3:-3,3:-3]
        self.assertGreater(v[:,:,2].mean(),.7)
        np.testing.assert_allclose(np.median(v[v[:,:,2]>0,:2],0),[.75,-.5],atol=.12)

    def test_crop_alignment(self):
        engine=HD((1920,1080),(.42,.34,.22,.25))
        l,t,r,b=engine.rect
        self.assertTrue(engine.local)
        self.assertGreater(min(l,t),0)
        a=np.random.default_rng(32).integers(0,256,(1080,1920),np.uint8)
        warp=np.empty((45,80,2),np.float32)
        warp[:]=[4,-2]
        registered=engine.register(a,warp)
        np.testing.assert_array_equal(registered,a[t-6:b-6,l+12:r+12])
        self.assertEqual(engine.compensated,1)

    def test_geometry(self):
        from hd_export import Geometry
        import gzip
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            with Geometry(Path(tmp),(3840,2160)) as geometry:
                score=np.zeros((144,256),np.uint8)
                score[36:72,64:128]=255
                mask=np.zeros((45,80),bool)
                mask[10:24,18:42]=True
                geometry.draw(np.zeros((2160,3840,3),np.uint8),score,mask,0,0,None)
            with gzip.open(Path(tmp)/'contours.jsonl.gz','rt') as stream:row=json.loads(stream.readline())
            self.assertEqual(len(row['predicted']),1)
            np.testing.assert_allclose(np.min(row['predicted'][0]['xy'],axis=0),[960,540],atol=2)
            self.assertEqual(len(row['excluded']),1)

    def test_fractional_timing(self):
        fps=30000/1001
        n=2*round(3*fps)
        y,x=np.mgrid[:45,:80]
        raw=np.zeros((n-1,45,80,3),np.float32)
        raw[:,:,:,2]=1
        delta=np.diff(np.sin(2*np.pi*78/60*np.arange(n)/fps))
        raw[:,:,:,1]=delta[:,None,None]*np.exp(-((x-40)**2+(y-22)**2)/18)*.8
        scores=np.zeros((n,144,256),np.uint8)
        r,s,_=assess(raw,scores,[1]*(n-1),fps)
        self.assertEqual((s,len(r.spots)),(6,1))
        self.assertAlmostEqual(r.spots[0].bpm,78,delta=2)
        self.assertEqual(len(r.spots[0].xy),n)
        self.assertEqual(assess(raw,scores,[0]*(n-1),fps)[0].status,'frozen')
        self.assertFalse(assess(raw,scores,[1]*(n-1),fps,roi=(0,0,.2,.4))[0].spots)

    def test_roundtrip(self):
        size=(1920,1080)
        rate=Fraction(30000,1001)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out=Path(tmp)/'sample.mp4'
            a=np.full((1080,1920,3),72,np.uint8)
            a[-12:]=223
            with encode(out,size,rate,180) as send:
                for k in range(180):send(a)
            self.assertEqual(probe(out),(size,rate,0,180))
            imgs=list(frames(out,size,0,2))
            self.assertEqual(len(imgs),2)
            for im in imgs:self.assertGreater(im[-8:].mean(),210)


if __name__=='__main__':
    unittest.main()
