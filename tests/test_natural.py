"""固定倍率、读出校正和入出点一致性回归测试。"""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from motion import NATURAL, STRONG, solve, solve_span
from samples import warp


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.m = dict(w=3840, h=2160, n=240, fps='60000/1001', rtmd=True, path='synthetic.mp4', id='test')
        self.r = np.zeros((240, 10))
        t = np.arange(240)
        self.r[:, 2] = self.r[:, 7] = 1
        self.r[:, 3:5] = np.column_stack((1920 + 790 * np.sin(t * 0.061), 1080 + 424 * np.cos(t * 0.075)))
        self.r[:, 8:10] = self.r[:, 3:5] + [54, -7]
        self.r[:, 5:7] = [600, 390]
        self.r[1:, :2] = np.diff(self.r[:, 3:5], axis=0)
        self.data = (self.r, np.zeros((240, 2)), dict(correlation=[0, 0]))
        read = patch('natural.readout', return_value=0.013313)
        self.read = read.start()
        self.addCleanup(read.stop)

    def test_fixed_and_natural(self):
        p = solve(self.m, self.data, NATURAL)
        np.testing.assert_allclose(p['zoom'], 2.1)
        self.assertGreater(np.abs(p['skew']).max(), 0)
        loc = self.r[:, 3:5] - [1920, 1080]
        dst = (loc + p['shift'] + p['skew'] * loc[:, 1:2]) * p['zoom'][:, None]
        self.assertGreater(np.std(dst[:, 0]), 5)
        self.assertLess(np.std(dst[:, 0]), np.std(loc[:, 0]) * 0.35)

    def test_fallback_missing_metadata(self):
        self.m['rtmd'] = False
        p = solve(self.m, self.data, NATURAL)
        self.read.assert_not_called()
        np.testing.assert_array_equal(p['skew'], 0)
        self.assertAlmostEqual(p['zoom'].min(), 2.1)

    def test_disable_rolling(self):
        p = solve(self.m, self.data, dict(NATURAL, rolling=0))
        np.testing.assert_array_equal(p['skew'], 0)
        np.testing.assert_allclose(p['zoom'], 2.1)
        original = solve(self.m, self.data, STRONG)
        np.testing.assert_array_equal(original['skew'], 0)

    def test_bad_readout(self):
        self.read.return_value = 0.06
        p = solve(self.m, self.data, NATURAL)
        np.testing.assert_array_equal(p['skew'], 0)

    def test_tracking_loss(self):
        self.r[50:100, 7] = 0
        p = solve(self.m, self.data, NATURAL)
        self.assertTrue(p['warn'][50:100].all())
        self.assertTrue(np.isfinite(p['shift']).all())
        np.testing.assert_array_equal(p['skew'][50:100], 0)
        np.testing.assert_allclose(p['zoom'], 2.1)

    def test_zero_strength(self):
        p = solve(self.m, self.data, dict(NATURAL, strength=0))
        np.testing.assert_array_equal(p['shift'], 0)
        np.testing.assert_array_equal(p['zoom'], 1)
        np.testing.assert_array_equal(p['skew'], 0)

    def test_corners_and_airframe(self):
        self.r[30:50, 8:10] = [300, 195]
        self.r[90:95, 8:10] = [3540, 1965]
        p = solve(self.m, self.data, NATURAL)
        half = np.array([1920, 1080])
        k = p['skew']
        self.assertLessEqual(abs(k[:, 0]).max(), 0.021)
        self.assertLessEqual(abs(k[:, 1]).max(), 0.014)
        for signs in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            pos = half * signs / p['zoom'][:, None] - p['shift']
            pos[:, 1] /= 1 + k[:, 1]
            pos[:, 0] -= k[:, 0] * pos[:, 1]
            self.assertTrue((abs(pos) <= half + 1e-5).all())
            body = self.r[:, 8:10] - half + self.r[:, 5:7] * signs / 2
            dst = (body + p['shift'] + k * body[:, 1:2]) * p['zoom'][:, None]
            self.assertTrue((abs(dst) <= half + 1e-5).all())

    def test_single_frame(self):
        p = solve_span(self.m, self.data, NATURAL, 40, 41)
        self.assertEqual(p['zoom'].shape, (240,))
        self.assertTrue(np.isfinite(p['shift']).all())

    def test_independent_range(self):
        self.r[0, 5:7] = [1450, 1700]
        p = solve_span(self.m, self.data, NATURAL, 10, 200)
        self.assertLess(solve(self.m, self.data, NATURAL)['zoom'][0], 1.2)
        np.testing.assert_allclose(p['zoom'][10:200], 2.1)
        np.testing.assert_array_equal(p['zoom'][:10], 1)
        np.testing.assert_array_equal(p['skew'][200:], 0)
        self.assertRaises(ValueError, solve_span, self.m, self.data, NATURAL, 140, 110)

    def test_interval_keyframes(self):
        cfg = dict(NATURAL, keys=[dict(frame=78, strength=40, crop=184, x=55, y=46)])
        p = solve_span(self.m, self.data, cfg, 45, 125)
        np.testing.assert_allclose(p['zoom'][45:125], 1.84)

    def test_false_edge_cannot_whip_camera(self):
        self.r[75:85, 3:5] = self.r[75:85, 8:10] = [[50, 40], [3790, 2120]] * 5
        self.r[75:85, 5:7] = [100, 80]
        p = solve(self.m, self.data, NATURAL)
        self.assertFalse(p['protected'][75:85].any())
        self.assertTrue(p['warn'][75:85].all())
        np.testing.assert_array_equal(p['skew'][75:85], 0)
        self.assertLess(np.linalg.norm(np.diff(p['shift'], n=2, axis=0), axis=1).max(), 100)
        self.assertEqual(np.ptp(p['zoom']), 0)

    def test_no_target_keeps_low_crop_and_no_shear(self):
        self.r[:, 7] = 0
        p = solve(self.m, self.data, NATURAL)
        self.assertFalse(p['protected'].any())
        self.assertTrue(p['warn'].all())
        self.assertLess(p['zoom'].max(), 1.12)
        np.testing.assert_array_equal(p['skew'], 0)

    def test_fast_pan_without_corners(self):
        self.r[89:94, 2] = 0
        self.r[89:94, :2] = 0
        p = solve(self.m, self.data, NATURAL)
        self.assertTrue(p['protected'][89:94].all())
        np.testing.assert_array_equal(p['skew'][89:94], 0)
        self.assertLess(np.linalg.norm(np.diff(p['shift'][80:96], n=2, axis=0), axis=1).max(), 40)

    def test_fixed_when_rolling_toggled(self):
        p = solve(self.m, self.data, NATURAL)
        q = solve(self.m, self.data, dict(NATURAL, rolling=0))
        np.testing.assert_array_equal(p['zoom'], q['zoom'])
        np.testing.assert_array_equal(p['protected'], q['protected'])

    def test_range_respects_disabled_region(self):
        opts = dict(NATURAL, regions=[dict(range=[80, 120], options=dict(mode=0, strength=0))])
        p = solve_span(self.m, self.data, opts, 40, 190)
        np.testing.assert_array_equal(p['skew'][90:110], 0)
        np.testing.assert_array_equal(p['zoom'][90:110], 1)
        np.testing.assert_array_equal(p['shift'][90:110], 0)
        self.assertTrue(p['protected'][50:70].all())

    def test_exact_span_input(self):
        from app import parse_span
        self.assertEqual(parse_span('814-1233', 1860), [813,1232])
        self.assertEqual(parse_span(' 2 – 2 ', 2), [1,1])
        for value in ('0-5','3-2','2-1001','2-','2.1-3','4'):
            self.assertRaises(ValueError, parse_span, value, 1000)

    def test_plane_mapping(self):
        a = np.zeros((108, 192), np.uint16)
        a[10:90, 92:102] = 913
        rgb = warp(a, [10, 20], 1.5, self.m, 192, 108)
        np.testing.assert_array_equal(rgb, warp(a, [10, 20], 1.5, self.m, 192, 108, np.zeros(2)))
        chroma = warp(a[:, ::2].copy(), [0, 0], 1.0, self.m, 96, 108, np.array([0.015, 0]))
        full = warp(a, [0, 0], 1.0, self.m, 192, 108, np.array([0.015, 0]))
        for i in [20, 75]:
            left = np.flatnonzero(chroma[i] > 400)[0] * 2
            right = np.flatnonzero(full[i] > 400)[0]
            self.assertLessEqual(abs(left - right), 1)


if __name__ == '__main__':
    unittest.main()
