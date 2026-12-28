"""Run these tests with the app's Python environment."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import optics
from review import geometric_checks as measurements, failed

class Filters(unittest.TestCase):
    def test_front_stop(self):
        lens=dict(stop=dict(z=-1.,r=1.),surfaces=[
            dict(z=0.,r=2.,c=0.,after=1),dict(z=2.,r=2.,c=0.,after=0)])
        r=SimpleNamespace(lens=lens,worst=3.,five=np.array([2.]),rotated=np.array([4.]))
        m=measurements(r)
        self.assertEqual(m,dict(center=2.,edge=2.,ratio=1.,diameter=2.,air=None,clearance=1.,slope=0.,rms=4.))
        self.assertEqual(failed(m,{}),[])
        self.assertEqual(failed(m,m),[])
        self.assertEqual(failed(m,{'center':2.5,'rms':3.5}),['center','rms'])

    def test_internal_stop_and_cement(self):
        s=[dict(z=z,c=c,r=2.,after=i) for z,c,i in [(0.,.2,1),(2.,0.,2),(4.,0.,0),(5.,0.,3),(7.,0.,0)]]
        r=SimpleNamespace(lens=dict(stop=dict(z=4.25,r=1.),surfaces=s),worst=1.,
                          five=np.array([1.]),rotated=np.array([1.]))
        m=measurements(r)
        self.assertEqual(m['clearance'],.25)
        self.assertEqual(m['air'],1.)
        self.assertEqual(failed(m,dict(diameter=1.9,air=1.1)),['diameter','air'])
        self.assertAlmostEqual(m['edge'],2.-optics.sag(s[0],4.))
        self.assertAlmostEqual(m['ratio'],2./m['edge'])
        self.assertEqual(failed(m,dict(slope=.3,clearance=.4,edge=1.9)),['slope','clearance','edge'])

if __name__=='__main__':
    unittest.main()
