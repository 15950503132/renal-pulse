import unittest
import numpy as np
import cv2 as cv
from detector import shared_peak,FPS,WINDOW
from phantom import generate
from wave_phase import bank,PhaseBank,prepare_fields,analyze_phase,SCALES


class TestWavelet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(3)
        cls.bank=PhaseBank()
        cls.frames=[cv.cvtColor(f,6) for f,_ in generate(6,amplitude=.55,seed=1050)]
        cls.fields=prepare_fields(cls.bank,cls.frames)

    def test_zero_dc(self):
        for scale in SCALES:
            filters=bank(scale)
            self.assertLess(abs(filters.sum(axis=(1,2,3))).max(),1e-6)
            self.assertTrue(np.allclose(filters[::2],filters[::2,:,::-1,::-1]))
            self.assertTrue(np.allclose(filters[1::2],-filters[1::2,:,::-1,::-1]))

    def test_translation(self):
        ref=self.frames[0]
        shifted=cv.warpAffine(ref,np.float32([[1,0,.5],[0,1,-.25]]),ref.shape[::-1])
        field=self.bank.pairs(np.stack([ref,shifted]))[0,6:-6,6:-6]
        median=np.median(field[field[:,:,2]>0,:2],axis=0)
        np.testing.assert_allclose(median,[.5,-.25],atol=.08)

    def test_pulse_and_exclusions(self):
        r,sec=analyze_phase(self.frames,self.fields,hr=78)
        self.assertEqual((r.status,sec,len(r.spots)),('candidate',6,1))
        self.assertLess(abs(r.spots[0].bpm-78),3)
        self.assertLess(np.linalg.norm(r.spots[0].xy[60]-[395,169]),15)
        for args in [dict(hr=120),dict(roi=(0,0,.3,1))]:
            self.assertFalse(analyze_phase(self.frames,self.fields,**args)[0].spots)

    def test_quality(self):
        frozen=analyze_phase([self.frames[0]]*WINDOW,self.fields)[0]
        self.assertEqual(frozen.status,'frozen')
        fields=self.fields.copy()
        fields[5]=0
        self.assertEqual(analyze_phase(self.frames,fields)[1],4)
        fields[52]=0
        r,sec=analyze_phase(self.frames,fields)
        self.assertEqual((sec,r.status),(0,'unstable'))

    def test_shared_frequency(self):
        grid=np.indices((20,20)).reshape(2,-1).T
        p=np.full(len(grid),82)
        self.assertTrue(shared_peak(grid,p,82,np.ones(len(p)))[0])
        self.assertFalse(shared_peak(grid,p,82,np.full(len(p),.01))[0])
        p[grid[:,0]>6]=34
        self.assertFalse(shared_peak(grid,p,82,np.ones(len(p)))[0])


if __name__=='__main__':
    unittest.main(verbosity=2)
