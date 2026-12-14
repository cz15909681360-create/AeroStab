"""单机、编队、掉点、触边以及版本隔离的回归测试。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import formation
from media import ROOT
from motion import AIRCRAFT, NATURAL, MODES, analyze, blur, solve, solve_span, track_path


def synthetic(n=240, count=1):
    m = dict(w=3840, h=2160, n=n, fps='60000/1001', id='lock', path='synthetic.mp4', rtmd=True)
    raw = np.zeros((n, 10))
    shapes = np.zeros((n, 2, formation.MAX_SHAPES, 9))
    t = np.arange(n)
    center = np.column_stack(
        (
            1920 + 525 * np.sin(t * 0.062) + 26 * np.sin(t * 0.85),
            1080 + 175 * np.cos(t * 0.081) + 15 * np.sin(t * 1.3),
        )
    )
    raw[1:, :2] = np.diff(center, axis=0)
    raw[:, 2] = 1
    for j, dx in enumerate(np.linspace(-960, 960, count) if count > 1 else [0]):
        pos = center + [dx, 0.25 * dx]
        shapes[:, 0, j, :2] = shapes[:, 0, j, 4:6] = pos
        shapes[:, 0, j, 2:4] = [385, 204]
        shapes[:, 0, j, 6:] = [435, 20, 36]
    return m, raw, shapes


def track_data(n=240, count=1):
    m, raw, shapes = synthetic(n, count)
    single, group, auto = formation.tracks(m, raw, shapes, blur)
    return m, (group if auto else single, np.zeros((n, 2)), dict(correlation=[0.0, 0.0]))


class Formations(unittest.TestCase):
    def test_low_contrast_with_colored_trail(self):
        plane = np.full((360, 640, 3), 160, np.uint8)
        cv.line(plane, (0, 180), (306, 180), (65, 107, 137), 11)
        cv.fillPoly(
            plane,
            [
                np.int32(
                    [
                        [300, 177],
                        [316, 172],
                        [321, 157],
                        [331, 157],
                        [333, 172],
                        [353, 180],
                        [333, 188],
                        [331, 201],
                        [321, 201],
                        [316, 188],
                        [300, 183],
                    ]
                )
            ],
            (151, 151, 151),
        )
        shapes = formation.detect(plane)
        obs, keep = formation.select_candidates(shapes[None], np.array([320.0, 180.0]))
        self.assertEqual(keep.sum(), 1)
        self.assertLess(obs[0, 0, 2], 65)
        self.assertLess(np.linalg.norm(obs[0, 0, :2] - [325, 180]), 8)

    def test_white_and_colored_trails_keep_distinct_members(self):
        for color in ((214, 214, 214), (123, 126, 142), (65, 92, 131)):
            with self.subTest(trail=color):
                frame = np.full((360, 640, 3), 160, np.uint8)
                for y in (100, 180, 260):
                    cv.line(frame, (0, y), (301, y), color, 8)
                    pts = [
                        [299, y - 3],
                        [307, y - 5],
                        [312, y - 13],
                        [317, y - 13],
                        [318, y - 5],
                        [336, y],
                        [318, y + 5],
                        [317, y + 13],
                        [312, y + 13],
                        [307, y + 5],
                        [299, y + 3],
                    ]
                    cv.fillPoly(frame, [np.int32(pts)], (99, 99, 99))
                shapes = formation.smoke_cores(frame)
                obs, keep = formation.select_candidates(shapes[None], np.array([320.0, 180.0]))
                self.assertEqual(keep.sum(), 3)
                self.assertTrue(np.all(obs[0, keep[0], 2] < 44))

    def test_detection_lut_recovers_highlights_without_editing_source(self):
        from color import monitor

        sky = np.full((360, 640, 3), 189, np.uint8)
        cv.fillPoly(
            sky,
            [
                np.int32(
                    [
                        [299, 177],
                        [307, 175],
                        [312, 167],
                        [317, 167],
                        [318, 175],
                        [336, 180],
                        [318, 185],
                        [317, 193],
                        [312, 193],
                        [307, 185],
                        [299, 183],
                    ]
                )
            ],
            (184, 184, 184),
        )
        before = sky.copy()
        self.assertLess(np.ptp(monitor(sky)), 2)
        self.assertGreater(np.ptp(formation.lut_luma(sky)), 12)
        obs, keep = formation.select_candidates(formation.lut_detect(sky)[None], np.array([320.0, 180.0]))
        self.assertEqual(keep.sum(), 1)
        self.assertLess(np.linalg.norm(obs[0, 0, :2] - [315, 180]), 2)
        np.testing.assert_array_equal(sky, before)

    def test_assistance_keeps_original_member_and_rejects_unrelated_shapes(self):
        m, raw, shapes = synthetic(count=2)
        half = np.array([1920.0, 1080.0])
        pristine, keep = formation.select_candidates(shapes, half)
        need = np.zeros(m['n'], bool)
        need[40:50] = True
        keep[need, 1] = False
        expected = np.full(m['n'], 2)
        for noise in (True, False):
            alt = shapes.copy()
            if noise:
                alt[:, 0, 1, [1, 5]] += 660
            obs = pristine.copy()
            accepted = keep.copy()
            count = formation.fill_members(raw, obs, accepted, alt, need, expected, half, 20)
            self.assertEqual(count, 0 if noise else 10)
            np.testing.assert_array_equal(obs[keep], pristine[keep])
            np.testing.assert_array_equal(accepted[:, 0], True)
            np.testing.assert_array_equal(accepted[need, 1], not noise)

    def test_non_log_and_consistent_log_skip_second_pass(self):
        m, raw, shapes = synthetic(count=2)
        obs, keep = formation.select_candidates(shapes, np.array([1920.0, 1080.0]))
        with patch('formation.av.open', side_effect=AssertionError('无需额外解码')):
            for gamma in ('s-log3-cine', 'rec709'):
                if gamma == 'rec709':
                    keep[40:50, 1] = False
                count = formation.recover_log(
                    dict(m, gamma=gamma), None, raw, obs, keep, blur, lambda: None, lambda x: None
                )
                self.assertEqual(count, 0)

    def test_background_low_contrast_translation(self):
        rng = np.random.default_rng(130)
        a = cv.resize(rng.integers(150, 165, (48, 80), np.uint8), (960, 540), interpolation=cv.INTER_CUBIC)
        b = np.roll(a, (-12, 32), axis=(0, 1))
        u = formation.cloud_image(a)
        v = formation.cloud_image(b)
        step = formation.cloud_step(u, v, [4, 4])
        np.testing.assert_allclose(step[:2], [32, -12], atol=0.8)
        self.assertGreater(step[2], 0.9)
        blank = np.zeros_like(u)
        np.testing.assert_array_equal(formation.cloud_step(blank, blank, [4, 4]), 0)

    def test_camera_bridge_and_foreground_recapture(self):
        m, d = track_data()
        r = d[0].copy()
        r[:, :2] = [8, 2]
        r[60:165, :3] = 0
        r[60:165, 7] = 0
        sky = np.tile(np.array([8.0, 2.0, 0.95]), (m['n'], 1))
        sky[95, :2] = [900, -930]
        sky[175:, :2] = [-75, 50]
        shape = r[:, 3:].copy()
        formation.bridge_cloud(r, sky, np.array([1920, 1080]), 60, blur)
        np.testing.assert_array_equal(r[:, 3:], shape)
        np.testing.assert_allclose(r[90:120, 0], 8, atol=0.1)
        self.assertTrue((r[85:105, 2] >= 0.5).all())
        np.testing.assert_allclose(r[175:, 0], 8)
        self.assertTrue(solve(m, (r, *d[1:]), AIRCRAFT)['warn'][80:150].all())

    def test_short_gap_does_not_use_unrelated_sky(self):
        m, d = track_data()
        orig = d[0]
        orig[75:77, :3] = 0
        r = orig.copy()
        sky = np.tile(np.array([-78.0, 60.0, 0.96]), (m['n'], 1))
        formation.bridge_cloud(r, sky, np.array([1920, 1080]), 60, blur)
        np.testing.assert_array_equal(r, orig)

    def test_union_covers_members_and_manual_single(self):
        for nplanes in (1, 2, 4, 7):
            m, raw, shapes = synthetic(count=nplanes)
            one, group, auto = formation.tracks(m, raw, shapes, blur)
            self.assertEqual(auto, nplanes > 1)
            self.assertTrue((group[:, 10] == nplanes).all())
            self.assertTrue((one[:, 11] == 0).all())
            self.assertTrue((group[:, 11] == 1).all())
            np.testing.assert_allclose(one[:, 5], 385)
            np.testing.assert_allclose(group[:, 5], 2305 if nplanes > 1 else 385)
            np.testing.assert_allclose(np.diff(one[:, 3:5], axis=0), raw[1:, :2], atol=1e-8)

    def test_no_one_frame_group(self):
        m, raw, shapes = synthetic(count=2)
        shapes[:98, 0, 1] = 0
        shapes[101:, 0, 1] = 0
        self.assertFalse(formation.tracks(m, raw, shapes, blur)[2])

    def test_short_group_followed_by_empty_sky(self):
        m, raw, shapes = synthetic(n=2400, count=4)
        shapes[130:] = 0
        self.assertTrue(formation.tracks(m, raw, shapes, blur)[2])

    def test_cache_switch_does_not_decode(self):
        m, raw, shapes = synthetic(count=2)
        one, group, automatic = formation.tracks(m, raw, shapes, blur)
        (ROOT / 'temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'temp') as tmp:
            root = Path(tmp)
            cache = track_path(m, root, AIRCRAFT, 1080)
            self.assertNotEqual(cache, track_path(m, root, NATURAL, 1080))
            cache.parent.mkdir()
            np.savez_compressed(
                cache,
                single=one,
                group=group,
                automatic=automatic,
                cloud=np.zeros((m['n'], 3)),
                imu=raw[:, :2],
                info='{}',
            )
            with patch('motion.proxy', side_effect=AssertionError('切换不应解码')):
                for target, expected in ((0, group), (1, one), (2, group)):
                    loaded = analyze(m, root, dict(AIRCRAFT, target=target))
                    np.testing.assert_array_equal(loaded[0], expected)


class LockTests(unittest.TestCase):
    def setUp(self):
        self.half = np.array([1920, 1080])
        read = patch('natural.readout', return_value=0.013313)
        read.start()
        self.addCleanup(read.stop)

    def assert_in_frame(self, p, raw):
        k = p['skew']
        for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            pos = self.half * signs / p['zoom'][:, None] - p['shift']
            pos[:, 1] /= 1 + k[:, 1]
            pos[:, 0] -= k[:, 0] * pos[:, 1]
            self.assertTrue((abs(pos) <= self.half + 1e-5).all())
            b = raw[:, 8:10] - self.half + raw[:, 5:7] * signs / 2
            result = (b + p['shift'] + k * b[:, 1:2]) * p['zoom'][:, None]
            self.assertTrue((abs(result[p['protected']]) <= self.half + 1e-5).all())

    def test_defaults_and_fixed_scale(self):
        self.assertEqual(MODES[AIRCRAFT['mode']], '飞机锁定')
        self.assertEqual(AIRCRAFT['target'], 0)
        m, d = track_data()
        p = solve(m, d, AIRCRAFT)
        np.testing.assert_allclose(p['zoom'], 2.1)
        self.assertTrue(p['protected'].all())
        center = d[0][:, 3:5] - self.half
        result = (center + p['shift'] + p['skew'] * center[:, 1:2]) * 2.1
        self.assertLess(abs(result).max(), 0.001)
        self.assertGreater(abs(p['skew']).max(), 0.0)
        self.assert_in_frame(p, d[0])

    def test_formation_uses_wider_view(self):
        m, d = track_data(n=241, count=4)
        p = solve(m, d, AIRCRAFT)
        self.assertEqual(np.ptp(p['zoom']), 0.0)
        self.assertLess(p['zoom'][0], 1.65)
        self.assertTrue(p['protected'].all())
        self.assert_in_frame(p, d[0])

    def test_edge_allows_short_loss_without_rebound(self):
        m, d = track_data()
        r = d[0]
        t = np.arange(m['n'])
        r[:, 3:5] = r[:, 8:10] = np.column_stack(
            (np.full(len(t), 1920), 1080 - 988 * np.exp(-(((t - 120) / 9) ** 2)))
        )
        r[:, 5:7] = [670, 300]
        r[1:, :2] = np.diff(r[:, 3:5], axis=0)
        p = solve(m, d, dict(AIRCRAFT, rolling=0))
        self.assertTrue(p['warn'][120])
        self.assertEqual(len(p['shift']), len(t))
        self.assert_in_frame(p, r)
        actual = r[:, 3:5] + p['shift']
        self.assertLess(np.max(abs(np.diff(actual, n=2, axis=0))), 7.0)

    def test_dropouts_and_false_detections(self):
        m, d = track_data(n=239)
        r = d[0]
        r[15:42, 7] = 0
        r[80:88, 3:5] = r[80:88, 8:10] = [[20, 20], [3800, 2140]] * 4
        p = solve(m, d, AIRCRAFT)
        self.assertFalse(p['protected'][80:88].any())
        self.assertTrue(p['warn'][15:42].all())
        np.testing.assert_array_equal(p['skew'][15:42], 0)
        self.assert_in_frame(p, r)
        self.assertTrue(np.isfinite(p['shift']).all())

    def test_no_target_zero_and_single_frames(self):
        m, d = track_data()
        for cfg in (dict(AIRCRAFT, strength=0), dict(AIRCRAFT, crop=100)):
            p = solve(m, d, cfg)
            np.testing.assert_allclose(p['zoom'], 1.0)
            np.testing.assert_allclose(p['shift'], 0.0, atol=1e-8)
            np.testing.assert_allclose(p['skew'], 0.0, atol=1e-8)
        for n in (1, 2, 3, 7, 31):
            p = solve_span(m, d, AIRCRAFT, 40, 40 + n)
            self.assert_in_frame(p, d[0])
            np.testing.assert_array_equal(p['zoom'][:40], 1)
            np.testing.assert_array_equal(p['zoom'][40 + n :], 1)
        d[0][:] = 0
        p = solve(m, d, AIRCRAFT)
        self.assertTrue(p['warn'].all())
        np.testing.assert_array_equal(p['zoom'], 1.0)

    def test_rolling_off_and_zoom_limit_from_keyframes(self):
        m, d = track_data()
        cfg = dict(AIRCRAFT, rolling=0, crop=300, keys=[dict(frame=110, crop=182, strength=90, x=55, y=45)])
        p = solve_span(m, d, cfg, 8, 211)
        np.testing.assert_array_equal(p['skew'], 0)
        np.testing.assert_allclose(p['zoom'][8:211], 1.82)
        self.assert_in_frame(p, d[0])


if __name__ == '__main__':
    unittest.main()
