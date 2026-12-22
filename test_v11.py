import unittest
import numpy as np
from test_v10 import phantom
from v11_phase import spectrum,region,tensor_pool,detect
from v11_series import combine,aggregate,link
from v11_cases import OUT,load
from v11_bridge import track

def waves(rate=90):
    result=[]
    for j in range(3):
        n=120
        t=(np.arange(n)+20*j)/20
        signal=np.column_stack([np.sin(2*np.pi*rate/60*t),np.zeros(n)])*(-1)**j
        s=dict(xy=np.tile([30.,40.],(n,1)).tolist(),bpm=rate,method='region' if j==1 else 'provisional')
        result.append(dict(nodes=[dict(signal=signal,spot=s,center=20*j+60,start=20*j)]))
    return result

class V11Test(unittest.TestCase):
    def test_sign_invariance(self):
        d=phantom()
        f=spectrum(d)
        a,m=tensor_pool(f,d['shape'])
        f['coeff'][:,::2]*=-1
        b,_=tensor_pool(f,d['shape'])
        np.testing.assert_allclose(a,b)
        self.assertTrue(np.isfinite(a).all())
    def test_constant(self):
        info=phantom();info['d'][:]=0
        self.assertEqual(detect(spectrum(info),info),[])
    def test_region_and_mask(self):
        info=phantom()
        f=spectrum(info)
        result=region(f,info)
        self.assertTrue(result)
        self.assertLessEqual(abs(result[0]['bpm']-90),2)
        self.assertFalse(region(f,info,120))
        info['masks'][:]=True
        self.assertFalse(region(f,info))
    def test_cycle_accounting(self):
        rows=waves()
        events=aggregate(rows,20)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['unique_frames'],160)
        self.assertEqual(events[0]['cycles'],12)
        self.assertEqual(events[0]['rate'],90)
    def test_unanchored(self):
        rows=waves()
        rows[1]['nodes'][0]['spot']['method']='provisional'
        self.assertEqual(aggregate(rows,20),[])
    def test_link_guards(self):
        for defect in ['gap','motion','rate','same_time']:
            rows=waves()
            q=rows[-1]['nodes'][0]
            if defect=='gap':rows.insert(1,dict(nodes=[]))
            if defect=='motion':q['spot']['xy']=np.asarray(q['spot']['xy'])+80
            if defect=='rate':q['spot']['bpm']=105
            if defect=='same_time':q['center']=80
            self.assertEqual(aggregate(rows,20),[])
    def test_no_landmarks(self):
        f=np.zeros((5,40,40),np.uint8)
        self.assertEqual(track(f,f.astype(bool))['status'],'insufficient_features')
    @unittest.skipUnless((OUT/'new.json').exists(),'Numeric archives not available')
    def test_accounting(self):
        for tag in ['dev','renal','new']:
            r=load(OUT/(tag+'.json'))
            for q in r.values():
                self.assertEqual(q['n'],q['hit']+q['wrong']+q['quiet'])
            self.assertGreaterEqual(r['v11']['hit'],r['v10']['hit'])

if __name__=='__main__':unittest.main()
