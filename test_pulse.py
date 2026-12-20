import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np

from detector import detect, similarity, WINDOW
from phantom import generate
from pipeline import analyze, validate
from run import demo

cv.setNumThreads(4)


def evaluate(hr=None, roi=(0, 0, 1, 1), **options):
    frames, truth = zip(*generate(seconds=6, **options))
    result = detect([cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in frames], hr, roi)
    return result, np.array(truth)


class PulseTest(unittest.TestCase):
    def test_local(self):
        for bpm, amp in [(54, .45), (78, 1.15), (120, .65), (144, .35)]:
            with self.subTest(bpm=bpm, amp=amp):
                r, truth = evaluate(bpm=bpm, amplitude=amp, seed=bpm)
                self.assertEqual(len(r.spots), 1)
                s = r.spots[0]
                distance = np.linalg.norm(s.xy - truth, axis=1)
                print("phantom", bpm, amp, "peak", s.bpm, "mean_error_px",
                      round(distance.mean(), 2), "max_error_px", round(distance.max(), 2))
                self.assertLessEqual(abs(s.bpm-bpm), 2)
                self.assertLess(distance.max(), s.radius)
                self.assertLess(distance.mean(), 16)

    def test_controls(self):
        for options in [dict(mode="global"), dict(mode="light"), dict(mode="diffuse"),
                        dict(mode="transient"), dict(amplitude=0), dict(bpm=24),
                        dict(hr=106), dict(roi=(0, 0, .35, 1)), dict(stop=4)]:
            with self.subTest(options=options):
                r, _ = evaluate(**options)
                print("control", options, r.status)
                self.assertFalse(r.spots)
                if options.get("mode")=="diffuse":
                    self.assertEqual(r.status, "diffuse")

    def test_texture_and_cut(self):
        blank = np.zeros((360, 640), np.uint8)
        self.assertEqual(detect([blank]*WINDOW).status, "frozen")
        self.assertEqual(detect([blank,blank+1]*(WINDOW//2)).status, "texture")
        textured = np.random.default_rng(7).integers(40, 190, blank.shape, dtype=np.uint8)
        self.assertEqual(detect([blank,blank+1]*15+[textured,textured+1]*45).status, "unstable")

    def test_registration_outliers(self):
        p = np.random.default_rng(81).uniform(0, 350, (250, 2))
        matrix = np.array([[.99, -.04, 8], [.04, .99, -4]])
        q = cv.transform(p[:, None], matrix)[:, 0]
        q[::5] += 20
        estimate, mask = similarity(p, q)
        self.assertTrue(np.allclose(estimate, matrix))
        self.assertEqual(mask.sum(), 200)

    def test_bad_arguments(self):
        for args in [(-1, 6, 80, (0, 0, 1, 1)), (0, 5, None, (0, 0, 1, 1)),
                     (0, 6, 200, (0, 0, 1, 1)), (0, 6, None, (0, .7, .1, .7))]:
            with self.assertRaises(ValueError):
                validate(*args)

    def test_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, rows = demo(Path(tmp)/"模拟测试", progress=lambda msg: None)
            self.assertEqual([len(r["spots"]) for r in rows], [1, 1, 0, 0, 0, 0])
            self.assertEqual(rows[0]["spots"][0]["bpm"], 78)
            self.assertEqual(ff.count_frames_and_secs(str(out/"overlay.mp4"))[0], 320)
            data = json.loads((out/"analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(data["windows"], rows)
            self.assertIn("合成数据", (out/"index.html").read_text(encoding="utf-8"))
            part = Path(tmp)/"part"
            sub = analyze(out.parent/"phantom.mp4", part, 1.0, 6.75,
                          progress=lambda msg: None, synthetic=True)
            self.assertEqual(len(sub), 1)
            self.assertEqual(ff.count_frames_and_secs(str(part/"overlay.mp4"))[0], 135)
            self.assertIn("4.0,3.0,candidate", (part/"windows.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
