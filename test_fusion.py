import unittest
import numpy as np
import cv2 as cv
from phantom import generate
from deform import analyze_window,fit_field
from detector import WINDOW

cv.setNumThreads(4)


class TestFusion(unittest.TestCase):
    def test_wmv_trim(self):
        from vip_frames import video, ATLAS
        source=ATLAS.parent/'VesselV3/renal/icu-60-99-s001.wmv'
        if not source.exists():
            self.skipTest('Local WMV unavailable')
        def frames(start,duration):
            return np.array([frame[::8,::8].copy() for frame in video(source,start,duration)])
        continuous=frames(0,72)
        np.testing.assert_array_equal(frames(42,30),continuous[42*20:])
        np.testing.assert_array_equal(frames(58,6),continuous[58*20:64*20])

    def run_case(self,amp=1.15,cut=False):
        frames,truth=zip(*generate(6,deformation=6.,amplitude=amp))
        gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in frames]
        # Deliberately overlap the simulated pulse with a synthetic high-score
        # region. The vein prior must never act as an artery detector or veto.
        p=np.zeros((WINDOW,180,320),np.uint8)
        p[:,70:105,160:200]=230
        if cut:
            gray[:10]=[np.zeros_like(gray[0])]*10
        r,details=analyze_window(gray,p)
        if amp:
            self.assertEqual(len(r.spots),1)
            self.assertAlmostEqual(r.spots[0].bpm,78,delta=2)
            self.assertLess(np.linalg.norm(r.spots[0].xy[len(r.spots[0].xy)//2]-truth[60]),12)
        return r,details

    def test_warp_and_local_pulse(self):
        for amplitude in (1.15,.55):
            r,details=self.run_case(amplitude)
            v=details['variants']
            self.assertEqual(details['seconds'],6)
            self.assertLess(v['fusion']['median_step_px'],.5*v['rigid']['median_step_px'])
            self.assertTrue(details['vip_track_fraction'][0]>0)

    def test_warp_only(self):
        r,_=self.run_case(0.)
        self.assertEqual(r.status,'quiet')

    def test_short(self):
        r,d=self.run_case(cut=True)
        self.assertEqual(d['seconds'],4)

    def test_constant_translation(self):
        x,y=np.mgrid[:8,:8].reshape(2,1,1,-1)
        val=np.ones((*x.shape,2))*[2.,3.]
        pred=fit_field(x,y,val,np.ones_like(x,dtype=float))
        np.testing.assert_allclose(pred,[[[2.,3.]]],atol=1e-6)

    def test_freeze(self):
        gray=[np.zeros((360,640),np.uint8)]*WINDOW
        r,_=analyze_window(gray,np.ones((WINDOW,180,320),np.uint8)*255)
        self.assertEqual(r.status,'frozen')


if __name__=='__main__':
    unittest.main(verbosity=2)
