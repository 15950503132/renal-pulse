"""V10 offline regression checks, no raw video required."""
import unittest
import numpy as np
from v10_phase import detect, spectrum, clear_path
from v10_challenge import OUT,load,CLIPS,CASES
from v10_eval import summarize

def phantom(width=9):
    y,x=np.mgrid[:20,:32]
    p=np.stack((x.ravel(),y.ravel()),axis=1).astype('f')*8+3.5
    dist=np.linalg.norm(p-[127.5,79.5],axis=1)
    path=np.tile(p,(120,1,1))
    t=(np.arange(120)-60)/20
    d=np.random.RandomState(5).normal(size=path.shape)*.015
    d[:,:,0]+=.3*np.sin(t[:,None]*2*np.pi*1.5)*np.exp(-.5*(dist/width)**2)
    return dict(path=path,d=d.astype('f'),sites=p,valid=np.ones(len(p),bool),shape=x.shape,
             fps=20.,masks=np.zeros((120,*x.shape),bool),fov=np.ones(x.shape,bool))

class TestV10(unittest.TestCase):
    def test_widespread_rejected(self):
        info=phantom(17)
        f=spectrum(info)
        self.assertGreater((f['fit'].max(0)>.30).mean(),.2)
        self.assertFalse(detect(f,info))
    def test_point(self):
        info=phantom()
        f=spectrum(info)
        p=detect(f,info)[0]
        self.assertLess(np.linalg.norm([p['x']-127.5,p['y']-79.5]),15)
        self.assertEqual(p['bpm'],90)
        self.assertEqual(detect(f,info,120),[])
        with self.assertRaises(ValueError):detect(f,info,180)
    def test_exclusion(self):
        info=phantom()
        self.assertTrue(clear_path(info['path'][:,0],info))
        info['masks'][42,0,0]=True
        self.assertFalse(clear_path(info['path'][:,0],info))
        info['masks'][:]=True
        self.assertFalse(detect(spectrum(info),info))
        info['masks'][:]=False
        info['fov'][:]=False
        self.assertFalse(detect(spectrum(info),info))
    def test_uniform_or_still(self):
        info=phantom()
        for a in (0,1):
            info['d'][:]=a*np.sin(np.arange(120)[:,None,None]*.4)
            f=spectrum(info)
            self.assertTrue(np.isfinite(f['fit']).all())
            self.assertEqual(detect(f,info),[])
    def test_power(self):
        f=spectrum(phantom())
        self.assertTrue(np.all((f['fit']>=0)&(f['fit']<=1.00001)))
    def test_single_event(self):
        info=phantom()
        info['d'][:]=0
        info['d'][55:65,280:380,0]=.5
        self.assertFalse(detect(spectrum(info),info))
    def test_control_denominators(self):
        rows=[dict(method=m,rate=0,amp=2.5,count=1) for m in ('v9','plain','v10')]
        self.assertEqual(summarize(rows)['v10']['n'],0)
        self.assertEqual(summarize(rows)['v10']['control_spots'],1)
    @unittest.skipUnless((OUT/'renal_summary.json').exists(),'native results not supplied')
    def test_frozen_cases(self):
        for tag,t in CLIPS:
            d=load(OUT/(tag+'.json'))
            self.assertEqual(d['center'],t)
            if d['status']=='ok':
                self.assertEqual([(v['kind'],v['rate'],v['amp']) for v in d['cases']],CASES)

if __name__=='__main__':unittest.main()
