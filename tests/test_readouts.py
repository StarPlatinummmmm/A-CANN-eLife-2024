"""Numerical contracts on synthetic inputs. No fitted biological target is asserted."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reproductions/tracking'))
from linear_experiments import Trace,events,means_by_direction,record,DT
from robust_phase import spectrum,compare
from figure4_backend import Traversal
from bimodal import phase_position_map


class TestReadouts(unittest.TestCase):
    def test_gate(self):
        from unittest.mock import patch
        # A short constant test input. Compare every update with an independent
        # Euler recurrence, including both edges of a silencing pulse.
        from linear_experiments import GRID, WIDTH, PROBE, TAU,TAU_V
        with patch('linear_experiments.trajectory',return_value=(np.zeros(40),0)):
            tr,r=record(3.,.001,onset_ms=3.,silence_ms=3.,keep_rates=True)
        u=np.zeros(512)
        v=u.copy()
        ker=np.roll(np.exp(-GRID**2/(2*WIDTH**2))/(np.sqrt(2*np.pi)*WIDTH),256)
        for j,off in enumerate(tr.silent):
            prev=u**2/(1+5*np.dot(u,u))
            rec=np.fft.irfft(np.fft.rfft(ker)*np.fft.rfft(prev))
            u+=DT/TAU*(-u-v+.19*np.exp(-GRID**2/(4*WIDTH**2))+rec*(not off))
            v+=DT/TAU_V*(3*u-v)
            u=np.maximum(u,0)
            expected=5000*u**2/(1+5*np.dot(u,u))*(not off)
            np.testing.assert_allclose(expected,r[j],atol=1e-10)
            self.assertAlmostEqual(v[PROBE],tr.adaptation[j])
        self.assertTrue(np.isnan(tr.displacement[tr.silent]).all())
        self.assertTrue((tr.probe[~tr.silent]>0).all())

    def test_modes(self):
        t=Traversal(np.array([0.,.2]),np.zeros(2),np.eye(2),np.array([0.,150.]),np.array([1,2]))
        a,b=phase_position_map(t,[0]),phase_position_map(t,[1])
        self.assertAlmostEqual(a.sum(),1.)
        self.assertGreater(abs(a-b).max(),0)
        self.assertTrue(np.isnan(phase_position_map(t,[])).all())

    def test_gap(self):
        x=np.arange(900.)
        gap=(x>310)&(x<510)
        t=Trace(x,np.zeros_like(x),np.cos(2*np.pi*x/100),np.ones_like(x),np.sin(2*np.pi*x/100)**2,np.zeros_like(x),gap)
        ev=events(t)
        self.assertTrue(ev)
        self.assertTrue(all(e['time_ms']<250 or e['time_ms']>=550 for e in ev))
        self.assertNotIn('post_error_rad',compare([],ev,310,510)['forward'])

    def test_spectral_peaks(self):
        s=np.arange(0,5,.001)
        _,_,peaks=spectrum(np.cos(2*np.pi*8.4*s)+.8*np.cos(2*np.pi*7.6*s),1)
        np.testing.assert_allclose([p['hz'] for p in peaks],[8.4,7.6],atol=.03)
        self.assertFalse(spectrum(np.ones_like(s),1)[2])

    def test_direction(self):
        x=means_by_direction(np.array([1.,2.,2.,1.]),np.array([3.,4.,1.,20.]))
        self.assertEqual(x['forward'],3.5)
        self.assertEqual(x['reverse'],1.)
        self.assertIsNone(means_by_direction(np.arange(8),np.ones(8))['reverse'])


if __name__=='__main__':
    unittest.main()
