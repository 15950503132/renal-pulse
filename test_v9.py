import unittest,tempfile
from pathlib import Path
import numpy as np
from v9_phase import cycles
from v9_validate import register,cardiac,distance,evaluate
from v9_eval import score,OUT,load

class V9(unittest.TestCase):
    def test_subpixel(self):
        for fps in [20,24,30]:
            t=np.arange(6*fps)/fps-3
            y=np.zeros((len(t),1,2));y[:,0,0]=.35*np.cos(2*np.pi*t*1.5)
            z,c,f,n=cycles(y,t,90)
            self.assertEqual(n,9)
            self.assertAlmostEqual(abs(z[0,0]),.35,places=2)
            self.assertGreater(c[0],.95)
            self.assertEqual(f[0],1)
    def test_transient(self):
        t=np.arange(120)/20-3
        y=np.zeros((120,1,2));y[40:60,0,0]=np.cos(2*np.pi*t[40:60])
        self.assertLess(cycles(y,t,60)[1][0],.35)
        self.assertIsNone(cycles(y[:40],t[:40],60))
    def test_alignment(self):
        anchors=[[x,y,x+3,y+5] for x in (20,50,80) for y in (20,50,80)]
        test=[[x,y,x+3,y+5] for x in [32,66] for y in [37,63]]
        pts,diag=register(anchors,test,[[40,40],[64,72]],2)
        np.testing.assert_allclose(pts,[[43,45],[67,77]],atol=.001)
        mask=np.zeros((100,100),'uint8');mask[45,43]=255
        self.assertEqual(distance(mask,pts)[0],0)
        self.assertLess(diag['max_check'],.01)
        with self.assertRaises(ValueError):register(anchors,test,[[14,15]],2)
        with self.assertRaises(ValueError):register(anchors,anchors[:4],[[38,40]],2)
        test[0][-1]+=10
        with self.assertRaises(ValueError):register(anchors,test,[[38,40]],2)
    def test_unverified(self):
        self.assertEqual(evaluate({},Path('.'))['status'],'unverified')
    def test_cardiac(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'rates.csv'
            p.write_text('video_s,bpm\n0,72\n1,73\n2,74\n')
            self.assertAlmostEqual(cardiac(p,0,2),73.)
            with self.assertRaises(ValueError):cardiac(p,0,3)
    @unittest.skipUnless((OUT/'summary.json').exists(),'requires V9 score files')
    def test_results(self):
        a=load(OUT/'scores.json')
        self.assertEqual(len(a),55*6)
        for method in ('blind','baseline','guided'):
            rows=[r for r in a if r['method']==method]
            self.assertEqual(sum(r['amp']>0 for r in rows),50)
            summary=next(r for r in load(OUT/'summary.json')['all'] if r['method']==method)
            self.assertEqual(summary['hit'],sum(r['hit'] for r in rows))
            self.assertFalse(any(r['line_hit'] and not r['hit'] for r in rows))

if __name__=='__main__':unittest.main()
