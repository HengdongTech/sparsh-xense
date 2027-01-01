"""在本目录运行 python -B -m unittest -v test_eval，无需视频、模型或 GPU。"""

import unittest

import numpy as np

from markers import assign, detect, score, summarize, track
from metrics import safe_ratio, saturation_mask, summary, psnr


def observation(points, valid, extras=()):
    """构造按起始编号排列的跟踪结果，同时保留未分配候选。"""
    points = np.asarray(points, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    candidates = np.vstack((points[valid], np.asarray(extras, dtype=float).reshape(-1, 2)))
    ids = np.full(len(points), -1, dtype=int)
    ids[valid] = np.arange(valid.sum())
    return points, valid, np.zeros(len(points)), candidates, np.ones(len(candidates)), ids


class AssignmentTests(unittest.TestCase):
    def test_integer_gate_preserves_fractional_distance(self):
        pred = np.array([[0., 0.]])
        candidates = np.array([[1.99, 0.], [1.01, 0.]])
        for gate in (11, 11.0):
            with self.subTest(gate_type=type(gate)):
                np.testing.assert_array_equal(assign(pred, candidates, gate), [1])

    def test_strict_radius(self):
        pred = np.zeros((1, 2))
        for gate in (9, 9.0, 11, 11.0):
            for offset, expected in ((-0.01, 0), (0, -1), (0.01, -1), (0.99, -1)):
                with self.subTest(gate=gate, offset=offset):
                    candidate = np.array([[gate + offset, 0.]])
                    np.testing.assert_array_equal(assign(pred, candidate, gate), [expected])

    def test_no_candidates(self):
        result = assign(np.array([[1., 1.], [2., 2.]]), np.empty((0, 2)), 11)
        np.testing.assert_array_equal(result, [-1, -1])

    def test_one_candidate_cannot_serve_two_ids(self):
        pred = np.array([[0., 0.], [4., 0.]])
        np.testing.assert_array_equal(assign(pred, np.array([[3.8, 0.]]), 9), [-1, 0])

    def test_candidate_order_does_not_define_identity(self):
        pred = np.array([[0., 0.], [12., 0.]])
        found = np.array([[11.5, 0.], [0.5, 0.]])
        np.testing.assert_array_equal(assign(pred, found, 9), [1, 0])

    def test_case71_gate_is_centered_on_prediction(self):
        # 末帧两个候选不变，换用不同历史得到的预测中心时应选中不同位置。
        found = np.array([[93.40, 221.09], [88.92, 206.67]])
        for center, expected in (([92.44, 215.27], 0), ([91.28, 210.17], 1)):
            np.testing.assert_array_equal(assign(np.array([center]), found, 9.), [expected])


class TrackingTests(unittest.TestCase):
    def test_translation_and_missing_frame(self):
        # 九个间距足够大的深色标记点，不依赖外部图像或插值。
        bg = np.full((320, 240, 3), 180, dtype=np.uint8)
        for y in (40, 80, 120):
            for x in (40, 80, 120):
                bg[y - 2:y + 3, x - 2:x + 3] = 10
        b, _ = detect(bg)
        self.assertEqual(len(b), 9)
        blank = np.full_like(bg, 180)
        missed = track(b, [blank])
        self.assertFalse(missed[1].any())
        np.testing.assert_array_equal(missed[5], np.full(len(b), -1))
        shifted = np.roll(bg, (-3, 2), axis=(0, 1))
        p, ok, *_ = track(b, [blank, shifted])
        self.assertTrue(ok.all())
        np.testing.assert_allclose(p, b + [2., -3.], atol=1e-6)


class ScoringTests(unittest.TestCase):
    def test_reference_visibility_motion_and_extras_use_distinct_denominators(self):
        # 前两点运动，第三点恰在静止阈值上，第四点参考无效。
        b = np.array([[0., 0.], [20., 0.], [40., 0.], [60., 0.]])
        ref = observation(b + [[3, 4], [3, 0], [.5, 0], [8, 0]], [1, 1, 1, 0])
        # 第二点漏检。第四点虽在重建侧配上编号，仍不进入 EPE。
        out = observation(b + [[0, 0], [90, 90], [1, 0], [2, 0]],
                          [1, 0, 1, 1], extras=[[85, 90]])
        row = score(b, ref, out, .5)
        self.assertEqual((row['visible'], row['motion'], row['matched']), (3, 2, 1))
        self.assertEqual((row['extra'], row['n_det']), (1, 4))
        summary = summarize([row])
        self.assertAlmostEqual(summary['miss'], 100 / 3)
        self.assertEqual(summary['miss_move'], 50.)
        self.assertEqual(summary['extra'], 25.)
        self.assertEqual(summary['false_motion'], 100.)
        self.assertEqual(summary['epe'], 5.)
        self.assertEqual(summary['n_angle'], 0)
        self.assertIsNone(summary['angle'])

    def test_no_matched_motion_is_undefined(self):
        b = np.array([[1., 1.], [2., 2.]])
        ref = observation(b + [2, 0], [1, 1])
        out = observation(b, [0, 0])
        summary = summarize([score(b, ref, out, .5)])
        self.assertEqual(summary['matched'], 0)
        self.assertEqual(summary['miss_move'], 100.)
        for key in ('epe', 'p50', 'p95', 'extra'):
            self.assertIsNone(summary[key])

    def test_swapping_ids_increases_epe_despite_same_candidate_set(self):
        b = np.array([[0., 0.], [10., 0.]])
        ref = observation(b + [2, 0], [1, 1])
        swapped = observation(ref[0][::-1], [1, 1])
        stats = summarize([score(b, ref, swapped, .5)])
        self.assertEqual(stats['epe'], 10.)
        self.assertEqual(stats['extra'], 0.)
        self.assertEqual(stats['miss_move'], 0.)

    def test_aggregate_pools_matched_points(self):
        # 第一帧三点仅匹配一个，误差 4。第二帧三点均匹配且误差 0。
        b = np.array([[0., 0.], [20., 0.], [40., 0.]])
        ref = observation(b + [2, 0], [1, 1, 1])
        out = observation(b + [6, 0], [1, 0, 0])
        stats = summarize([score(b, ref, out, .5), score(b, ref, ref, .5)])
        self.assertEqual(stats['matched'], 4)
        self.assertEqual(stats['moving'], 6)
        self.assertAlmostEqual(stats['miss_move'], 100 / 3)
        self.assertEqual(stats['epe'], 1.)
        self.assertEqual(stats['p50'], 0.)

    def test_stationary_reference_has_no_motion_denominator(self):
        b = np.array([[0., 0.], [20., 0.]])
        ref = observation(b, [1, 1])
        stats = summarize([score(b, ref, ref, .5)])
        self.assertEqual(stats['moving'], 0)
        self.assertIsNone(stats['miss_move'])
        self.assertIsNone(stats['epe'])
        self.assertEqual(stats['false_motion'], 0.)

    def test_safe_ratio(self):
        self.assertIsNone(safe_ratio(0, 0))
        self.assertIsNone(safe_ratio(1, 0))
        self.assertEqual(safe_ratio(0, 7), 0.)
        self.assertEqual(safe_ratio(1, 4), .25)

    def test_exact_saturation_limits(self):
        delta = np.array([[[-128, -127, -126], [127, 128, 129]]], dtype=np.int16)
        mask = saturation_mask(delta)
        self.assertEqual(mask.dtype, np.dtype(bool))
        np.testing.assert_array_equal(mask, [[[True, False, False], [False, False, True]]])


class EmptyGroupTests(unittest.TestCase):
    def test_no_scores_when_missing_roi_or_match(self):
        r=summary([])
        self.assertIsNone(r['roi_mae'])
        self.assertIsNone(r['roi_psnr'])
        self.assertIsNone(r['large'][2])
        self.assertIsNone(r['psnr'])
        self.assertEqual(psnr(0,3),'+inf')

    def test_missed_points_are_not_zero(self):
        b=np.array([[10.,10.]])
        row=score(b, observation(b+[1.,0.],[1]), observation(b,[0]), .5)
        row.update(mae=0,seam=1,seam_ref=1,seam_gap=0,mse=0,roi_n=12,roi_sse=0,roi_sum=0,
                   small=[1,0,0.],large=[0,0,0.])
        result=summary([row])
        self.assertEqual(result['small'],[1,0,None])
        self.assertEqual(result['roi_mae'],0.)
        self.assertEqual(result['miss_move'],100.)
        self.assertIsNone(result['epe'])

    def test_reject_unsigned_and_float(self):
        for dtype in (np.uint8,np.float32):
            with self.assertRaises(TypeError):
                saturation_mask(np.array([1],dtype=dtype))


if __name__ == '__main__':
    unittest.main()
