import unittest,re
from v8_inputs import OUT,load,np,cv
from v8_source import remove_affine,rank
from v8_refine import corrected
from v8_radial import radial

class V8(unittest.TestCase):
    def test_affine(self):
        x=np.random.default_rng(8).normal(size=(160,2))
        basis=np.column_stack([np.ones(len(x)),x])
        data=np.column_stack((2*x[:,0]+1,8*x[:,1]-x[:,0]))
        np.testing.assert_allclose(remove_affine(basis,data),0,atol=1e-10)

    def test_prior(self):
        img=np.full((180,320),255,'uint8')
        self.assertFalse(rank([],img))
        s=dict(x=130.,y=160.,score=.2)
        r=rank([s],img)[0]
        self.assertEqual((r['x'],r['y']),(130.,160.))
        self.assertAlmostEqual(r['rank_score'],.25)

    def test_centers(self):
        base=dict(x=301.,y=451.,bpm=72)
        fit=dict(x=100.,y=150.,bpm=74)
        self.assertEqual(corrected([base],[fit],[3,3])[0],dict(base,paired=True))
        for other in (dict(fit,bpm=98),dict(fit,x=220)):
            self.assertFalse(corrected([base],[other],[3,3])[0]['paired'])

    def test_two_sides(self):
        y,x=np.mgrid[-9:10,-9:10]
        xy=np.column_stack((x.ravel(),y.ravel()))*8.+[323.5,179.5]
        t=(np.arange(120)-60)/20
        wave=np.sin(2*np.pi*t*1.5)
        signal=(x/2*np.exp(-.5*((x/2)**2+(y/3.3)**2))).ravel()
        path=np.tile(xy,(120,1,1))
        path[:,:,0]+=wave[:,None]*signal
        info=dict(sites=xy,valid=np.ones(len(xy),bool),path=path,fps=20,masks=np.zeros((120,45,80),bool),fov=np.ones((45,80),bool))
        seed=dict(x=323.5,y=179.5,bpm=90)
        r=radial(info,seed)
        self.assertIsNotNone(r)
        self.assertLess(np.hypot(r['x']-323.5,r['y']-179.5),5)
        path[:,:,0]=xy[:,0]+wave[:,None]
        self.assertIsNone(radial(info,seed))

    @unittest.skipUnless((OUT/'index.html').exists(),'requires local report')
    def test_archive(self):
        for p in re.findall(r'(?:href|src|poster)="([^"]+)"',(OUT/'index.html').read_text(encoding='utf8')):
            if not p.startswith('https:'):self.assertTrue((OUT/p).is_file(),p)
        self.assertEqual(len(load(OUT/'replay.json')),40)
        self.assertEqual(len(load(OUT/'scores.json')),280)
        self.assertEqual(len(load(OUT/'gate.json')),224)
        cap=cv.VideoCapture(str(OUT/'review.mp4'))
        self.assertEqual(cap.get(5),24)
        n=0
        while True:
            ok,f=cap.read()
            if not ok:break
            self.assertEqual(f.shape,(640,1696,3))
            n+=1
        cap.release()
        self.assertEqual(n,192)
if __name__=='__main__':unittest.main()
