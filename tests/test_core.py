import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from motion import DEFAULTS, STRONG, align, metrics, solve
from color import monitor, cube, write_cube
from project import Project, Control, Stopped
import numpy as np
from samples import warp
from render import unique
from media import ROOT
import unittest
import tempfile


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.m = dict(w=3840, h=2160, n=240, fps='60000/1001')
        self.r = np.zeros((240, 8))
        self.r[:, 2] = self.r[:, 7] = 1
        self.r[:, 3:5] = [1920, 1080]
        self.r[:, 5:7] = [520, 210]
        self.data = self.r, np.zeros((240, 2)), dict(correlation=[0, 0])

    def add_motion(self, xy):
        self.r[:, 3:5] += xy
        self.r[1:, :2] = np.diff(xy, axis=0)

    def test_strong_lock(self):
        t = np.arange(240)
        self.add_motion(np.stack([900*np.sin(t*.08), 520*np.cos(t*.1)], axis=1))
        p = solve(self.m, self.data, STRONG)
        self.assertAlmostEqual(p['zoom'].max(), 3.)
        np.testing.assert_allclose(self.r[:,3:5]+p['shift'], np.tile([1920,1080],(240,1)), atol=.001)

    def test_asymmetric_bounds(self):
        self.r[:,3:5] = [2750,1230]
        self.r[:,5:7] = [1510,1420]
        raw = np.column_stack([self.r, np.tile([3050,1320],(240,1))])
        p = solve(self.m,(raw, *self.data[1:]), STRONG)
        ext = (abs(raw[:,8:10]+p['shift']-[1920,1080])+raw[:,5:7]/2)*p['zoom'][:,None]
        self.assertTrue((ext <= [1920,1080]).all())
        self.assertTrue((p['zoom'] < 1.55).all())

    def test_lock_lost(self):
        self.r[90:120,7] = 0.
        p = solve(self.m,self.data,STRONG)
        np.testing.assert_allclose(p['zoom'][90:120], 1)
        self.assertTrue(p['warn'][90:120].all())
        self.assertTrue(np.all(abs(p['shift']) <= (1-1/p['zoom'][:,None])*[1920,1080]+1e-6))

    def test_strong_limit(self):
        p = solve(self.m,self.data,dict(STRONG,crop=177))
        self.assertAlmostEqual(p['zoom'].max(),1.77)
        off = solve(self.m,self.data,dict(STRONG,strength=0))
        np.testing.assert_allclose(off['zoom'],1)
        np.testing.assert_allclose(off['shift'],0)

    def test_still(self):
        p = solve(self.m, self.data, DEFAULTS)
        self.assertTrue(np.allclose(p['zoom'], 1))
        self.assertTrue(np.allclose(p['shift'], 0))

    def test_pan(self):
        self.add_motion(np.column_stack([np.arange(240)*3, np.zeros(240)]))
        p = solve(self.m, self.data, DEFAULTS)
        self.assertLess(np.abs(p['shift'][50:-50]).max(), .1)

    def test_shake(self):
        self.add_motion(np.random.default_rng(2).normal(0, 9, (240, 2)))
        p = solve(self.m, self.data, DEFAULTS)
        stats = metrics(self.m, self.data, p)
        self.assertLess(stats['after'], stats['before']*.35)

    def test_crop(self):
        self.add_motion(np.random.default_rng(1).normal(0, 230, (240, 2)))
        for mode in [0, 1, 2, 3, 5]:
            p = solve(self.m, self.data, dict(DEFAULTS, mode=mode, crop=111))
            self.assertLessEqual(p['zoom'].max(), 1.110001)
            self.assertTrue(np.all(abs(p['shift']) <= (1-1/p['zoom'][:, None])*[1920, 1080]+1e-6))
            self.assertLess(np.max(abs(np.diff(p['zoom']))), .01)

    def test_zero_strength(self):
        self.add_motion(np.random.default_rng(1).normal(0, 230, (240, 2)))
        p = solve(self.m, self.data, dict(DEFAULTS, strength=0))
        self.assertTrue(np.allclose(p['zoom'], 1))

    def test_invalid_gyro(self):
        self.assertRaises(ValueError, solve, self.m, self.data, dict(DEFAULTS, mode=4))

    def test_correlation(self):
        d = np.random.default_rng(1).normal(size=(240, 2))
        self.r[:, :2] = d
        _, scores = align(self.r, d)
        self.assertGreater(min(scores), .99)

    def test_lost(self):
        self.r[:] = 0
        p = solve(self.m, self.data, DEFAULTS)
        self.assertTrue(p['warn'].all())
        self.assertTrue(np.isfinite(p['zoom']).all())

    def test_short(self):
        for k in (1, 2):
            d = self.r[:k], self.data[1][:k], {}
            p = solve(self.m, d, DEFAULTS)
            self.assertIsNone(metrics(self.m, d, p)['before'])

    def test_controls(self):
        c = Control()
        c.cancel = True
        self.assertRaises(Stopped, c.check)

    def test_identity_warp(self):
        a = np.arange(24, dtype=np.uint16).reshape(4, 6)
        np.testing.assert_array_equal(a, warp(a, [0, 0], 1, self.m, 6, 4))


class EngineeringTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'temp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'temp')
        self.folder = Path(self.tmp.name)

    def tearDown(self): self.tmp.cleanup()

    def test_lut(self):
        file = self.folder/'identity.cube'
        file.write_text('LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n')
        rgb = np.random.default_rng(2).integers(0, 256, (10, 15, 3), dtype=np.uint8)
        self.assertLessEqual(np.max(abs(monitor(rgb, str(file)).astype(float)-rgb)), 1)
        np.testing.assert_array_equal(rgb, monitor(rgb, '709', 0))
        self.assertTrue(np.all(np.diff(monitor(np.repeat(np.arange(256, dtype=np.uint8)
                        [None, :, None], 3, axis=2)).astype(float), axis=1) >= 0))
        write_cube(self.folder/'709.cube', '709', 100)
        self.assertEqual(cube(str(self.folder/'709.cube'))[0].shape, (49, 49, 49, 3))

    def test_recovery(self):
        project = Project(self.folder)
        project.set('pending', [{'k': 1}])
        project.close()
        project = Project(self.folder)
        self.assertEqual(project.get('pending'), [{'k': 1}])
        project.close()

    def test_cache(self):
        project = Project(self.folder)
        p = self.folder/'Cache'/('c'*20+'-1080.mp4')
        other = p.with_name('user.mp4')
        for f in [p, other]:
            f.write_bytes(b'1234')
        project.prune(0)
        self.assertFalse(p.exists())
        self.assertTrue(other.exists())
        project.close()

    def test_no_overwrite(self):
        a = unique(self.folder, 'clip', '.mov')
        a.touch()
        self.assertNotEqual(a, unique(self.folder, 'clip', '.mov'))


if __name__ == '__main__':
    unittest.main()
