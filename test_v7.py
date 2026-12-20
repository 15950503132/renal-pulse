import unittest
import numpy as np
from v7_motion import opposed,matches
from v7_collect import CACHE,OUT,load,cv

def toy(fps,uniform=False):
    y,x=np.mgrid[-12:13,-15:16]
    ref=np.stack([x.ravel()+15,y.ravel()+12],1).astype('f')*8+3.5
    n=6*fps
    t=np.arange(n)/fps
    signal=np.sin(2*np.pi*78/60*t)
    profile=np.ones_like(x) if uniform else x*np.exp(-.5*((x/2)**2+(y/3)**2))
    paths=np.tile(ref,(n,1,1))
    delta=np.zeros_like(paths)
    delta[:,:,0]=signal[:,None]*profile.ravel()
    return dict(path=paths,d=delta,sites=ref,valid=np.ones(len(ref),bool),shape=x.shape,
            fps=fps,fov=np.ones_like(x,bool),masks=np.zeros((n,*x.shape),bool))

class Motion(unittest.TestCase):
    def test_rate(self):
        for hz in (20,24):
            spots,_=opposed(toy(hz))
            self.assertTrue(spots)
            s=spots[0]
            self.assertEqual(s['bpm'],78)
            self.assertLess(np.hypot(s['x']-123.5,s['y']-99.5),14)

    def test_translation_and_mask(self):
        self.assertFalse(opposed(toy(20,True))[0])
        d=toy(20)
        d['masks'][:]=True
        self.assertFalse(opposed(d)[0])

    def test_timing(self):
        path=np.stack([np.arange(192),np.zeros(192)],axis=1)
        a=dict(xy=path[:144],bpm=90)
        b=dict(xy=path[48:],bpm=94)
        self.assertEqual(matches(a,b,48),0.)
        self.assertIsNone(matches(a,dict(b,bpm=98),48))
        self.assertIsNone(matches(a,b,12))

    @unittest.skipUnless((OUT/'lk.npz').exists(),'requires the offline evaluation')
    def test_native_frames(self):
        a=np.load(OUT/'lk.npz')
        np.testing.assert_allclose(a['pos'],a['xy'][96])
        self.assertEqual(len(a['xy']),192)
        d=load(OUT/'robot_fat_24_848'/'blind.json')
        for w in d['windows'][-2:]:
            for k in ['spots','opposed']:
                s=w[k][0]
                np.testing.assert_allclose([s['x'],s['y']],s['xy'][72],atol=.02)
        for name in ('D01','D03'):
            meta=load(CACHE/name/'label.json')
            self.assertLessEqual(meta['end_exclusive'],meta['ref'])
            self.assertLess(max(meta['frame_mae']),7)
            self.assertEqual(load(OUT/name/'blind.json')['windows'][0]['status'],'unstable')

    @unittest.skipUnless((OUT/'kidney_review.mp4').exists(),'requires rendered video')
    def test_playback(self):
        cap=cv.VideoCapture(str(OUT/'kidney_review.mp4'))
        self.assertEqual(cap.get(5),24)
        n=0
        while True:
            ok,image=cap.read()
            if not ok:break
            n+=1
            self.assertEqual(image.shape,(640,1696,3))
        cap.release()
        self.assertEqual(n,192)

if __name__=='__main__':unittest.main()
