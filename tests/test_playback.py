"""仅在 Qt 离屏后端检查播放与参数持久化，不向桌面派发输入。"""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from PySide6.QtWidgets import QApplication
from app import Window
from color import monitor
from media import ROOT, inspect, run, tool
from motion import AIRCRAFT, analyze
from project import Project
from widgets import Playback, PreviewLut, Reader, preview_image


class PlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'temp').mkdir(exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT / 'temp')
        cls.path = Path(cls.tmp.name) / '视频' / '单元测试.mp4'
        cls.path.parent.mkdir()
        run(
            [
                tool(),
                '-v',
                'error',
                '-f',
                'lavfi',
                '-i',
                'testsrc2=size=384x216:rate=30:duration=2',
                '-c:v',
                'libx264',
                '-g',
                '12',
                '-threads',
                '2',
                str(cls.path),
            ]
        )
        cls.m = inspect(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cached_monitor_exact(self):
        cube = Path(self.tmp.name) / '示例.cube'
        cube.write_text(
            'LUT_3D_SIZE 2\n' + '\n'.join(f'{b} {r} {g}' for b in (0, 1) for g in (0, 1) for r in (0, 1)),
            encoding='utf8',
        )
        rgb = np.random.default_rng(97).integers(0, 256, (80, 96, 3), np.uint8)
        rgb[0] = 0
        for lut, power in [('', 100), ('709', 0), ('709', 100), ('709', 54), (str(cube), 61)]:
            with self.subTest(lut=lut, power=power):
                cache = PreviewLut(lut, power)
                for frame in (rgb, rgb[:, ::-1].copy()):
                    np.testing.assert_array_equal(cache.apply(frame), monitor(frame, lut, power))

    def test_crop_overlay_survives_monitor_and_stays_out_of_video(self):
        src = np.full((180, 320, 3), 114, np.uint8)
        plan = dict(
            shift=np.zeros((1, 2)),
            zoom=np.array([2.0]),
            subject_box=np.array([[0.5, 0.5, 0.25, 0.2]]),
            warn=np.array([False]),
        )
        graded = preview_image(src, self.m, plan, 0, 4, 0.5, monitor)
        np.testing.assert_array_equal(graded[90, 80], [60, 231, 201])
        np.testing.assert_array_equal(graded[90, 120], [247, 222, 105])
        plan['warn'][:] = True
        graded = preview_image(src, self.m, plan, 0, 4, 0.5, monitor)
        np.testing.assert_array_equal(graded[90, 120], [255, 157, 66])
        np.testing.assert_array_equal(src, 114)
        np.testing.assert_array_equal(preview_image(src, self.m, plan, 0, 1, 0.5), src)

    def test_sequential_prefetch_and_midpoint(self):
        rd = Reader(self.path)
        self.addCleanup(rd.close)
        for mode in (0, 1, 2, 3, 4):
            with self.subTest(mode=mode):
                pl = Playback(self.path, self.m, None, 16, 30, mode, '709', 100, 0.46)
                try:
                    end = time.monotonic() + 6
                    next_index = 16
                    while next_index <= 30 and time.monotonic() < end:
                        result = pl.take(next_index == 16)
                        if result is None:
                            time.sleep(0.001)
                            continue
                        i, rgb = result
                        self.assertEqual(i, next_index)
                        expected = preview_image(rd.at(i), self.m, None, i, mode, 0.46, monitor)
                        np.testing.assert_array_equal(rgb, expected)
                        next_index += 1
                    self.assertEqual(next_index, 31)
                finally:
                    pl.close()
                self.assertFalse(pl.worker.is_alive())

    def test_error_instead_of_repeating_last_frame(self):
        pl = Playback(self.path, self.m, None, 59, 64, 1, '', 100, 0.5)
        self.addCleanup(pl.close)
        pl.worker.join(3)
        self.assertEqual(pl.take(True)[0], 59)
        self.assertRaises(ValueError, pl.take, False)

    def test_cancel_full_queue(self):
        pl = Playback(self.path, self.m, None, 0, 56, 1, '', 100, 0.5)
        deadline = time.monotonic() + 3
        while not pl.frames.full() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(pl.frames.full())
        pl.close()
        pl.close()
        self.assertFalse(pl.worker.is_alive())

    def test_default_switch_and_independent_legacy_settings(self):
        app = QApplication.instance() or QApplication([])
        out = Path(self.tmp.name) / 'AeroStab'
        db = Project(out)
        key = self.m['id']
        db.set('v12-params' + key, dict(AIRCRAFT, mode=7))
        db.close()
        analyze(self.m, out, AIRCRAFT)
        w = Window()
        self.addCleanup(w.load_meter.stop)
        w.load_meter.stop()
        # 临时原片位于工程本身的 temp 下，正式扫描会排除 AeroStab 输出目录。
        with patch('app.scan', return_value=[self.m]), patch.object(w, 'error', side_effect=AssertionError):
            w.open(self.path.parent, out, self.path)
        self.addCleanup(w.project.close)
        self.addCleanup(w.release)
        self.assertEqual(w.mode.currentText(), '飞机锁定')
        self.assertEqual(w.params, AIRCRAFT)
        self.assertEqual(w.target.currentIndex(), 0)
        self.assertIsNotNone(w.line.plan)
        with patch('motion.proxy', side_effect=AssertionError('应使用已有轨迹')):
            w.switch_target(2)
            self.assertEqual(w.tracking_label(), '编队')
            w.switch_target(1)
            self.assertEqual(w.tracking_label(), '单机')
            self.assertEqual(w.get_params(key)['target'], 1)
            w.history(False)
            self.assertEqual(w.tracking_label(), '编队')
        w.switch_mode(7)
        self.assertTrue(w.target.isHidden())
        w.replace_params(dict(AIRCRAFT))
        self.assertEqual(w.get_params(key), AIRCRAFT)
        self.assertEqual(w.project.get('v12-params' + key)['mode'], 7)
        self.assertFalse(w.target.isHidden())
        w.span = [6, 22]
        w.refresh_span()
        w.toggle()
        end = time.monotonic() + 6
        seen = []
        while w.timer.isActive() and time.monotonic() < end:
            app.processEvents()
            if not seen or seen[-1] != w.line.index:
                seen.append(w.line.index)
            time.sleep(0.001)
        self.assertEqual(seen, list(range(6, 23)))
        self.assertIsNone(w.playback)


if __name__ == '__main__':
    unittest.main()
