"""端到端离线检查，使用独立临时工程，不接管桌面。"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from media import ROOT, tool, run, inspect, scan
from project import process, Control, Stopped
from motion import analyze, DEFAULTS, NATURAL, solve
import hashlib
import tempfile
import unittest


class Pipeline(unittest.TestCase):
    def setUp(self):
        (ROOT/'temp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'temp')
        self.root = Path(self.tmp.name)
        self.source = self.root/'原片'/'素材.mp4'
        self.source.parent.mkdir()
        self.out = self.root/'AeroStab'
        run([tool(), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=30:duration=2',
            '-f', 'lavfi', '-i', 'sine=duration=2', '-c:v', 'libx264', '-c:a', 'aac', str(self.source)])
        self.m = inspect(self.source)
        self.job = dict(media=self.m, params=DEFAULTS, height=180,
                        settings={'cpu': True, 'preset': 4}, export=True)

    def tearDown(self): self.tmp.cleanup()

    def test_pipeline(self):
        digest = hashlib.sha256(self.source.read_bytes()).digest()
        result = process(self.job, self.out, Control(), lambda *_: None)
        self.assertEqual(result['frames'], 60)
        dest = Path(result['dest'])
        self.assertEqual(inspect(dest)['n'], 60)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).digest(), digest)
        data = analyze(self.m, self.out, dict(DEFAULTS, local=[10, 21]), height=180)
        plan = solve(self.m, data, dict(DEFAULTS, regions=[
                     dict(range=[8, 45], options=dict(mode=0, strength=0))]))
        self.assertEqual(plan['zoom'][30], 1)
        self.assertTrue((self.out/'Projects').exists())
        self.assertFalse(list((self.out/'Exports').glob('*.part*')))

    def test_natural_range_export(self):
        job = dict(self.job, params=NATURAL, settings=dict(cpu=True, preset=4, start=12, end=42))
        stats = process(job, self.out, Control(), lambda *_: None)
        self.assertEqual(stats['frames'], 30)
        self.assertEqual(inspect(Path(stats['dest']))['n'], 30)

    def test_cancel_and_retry(self):
        c = Control()
        c.cancel = True
        self.assertRaises(Stopped, process, self.job, self.out, c, lambda *_: None)
        c.cancel = False
        result = process(dict(self.job, export=False), self.out, c, lambda *_: None)
        self.assertEqual(result['frames'], 60)
        self.assertFalse(list((self.out/'Cache').glob('*.part*')))

    def test_modified_source(self):
        m = dict(self.m, id='replaced')
        self.assertRaises(ValueError, process, dict(self.job, media=m), self.out, Control(), lambda *_: None)


if __name__ == '__main__':
    unittest.main()
