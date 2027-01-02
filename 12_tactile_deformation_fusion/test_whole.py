"""全量训练的 CPU 逻辑测试。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from whole_train import loaded
from whole_labels import ANCHOR
from whole_check import conservative


class WholeTests(unittest.TestCase):
    def test_protected_indices(self):
        previous = np.array([[0., 0.], [2., 0.], [0., 3.], [.6, 0.]])
        other = np.full_like(previous, 7.)
        result = conservative(previous, other)
        np.testing.assert_array_equal(result[[0, 1, 3]], previous[[0, 1, 3]])
        np.testing.assert_array_equal(result[2], other[2])
        self.assertTrue(np.all((np.linalg.norm(result, axis=1) > .5) <=
                               (np.linalg.norm(previous, axis=1) > .5)))

    def test_load_order_and_split(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            (d/ANCHOR).mkdir()
            np.save(d/ANCHOR/'ssl_pairs_u8.npy', np.arange(4, dtype=np.uint8))
            np.savez(d/'part.npz',slots=[3,1],n=[2,1],values=np.array([[31]*4,[32]*4,[11]*4]))
            jobs=[dict(count=2,files=['part'])]
            slots, n, values, images = loaded(d,d,jobs,{1,3})
            np.testing.assert_array_equal(slots,[1,3])
            np.testing.assert_array_equal(n,[1,2])
            np.testing.assert_array_equal(values[:,0],[11,31,32])
            np.testing.assert_array_equal(images,[1,3])
            with self.assertRaises(RuntimeError):
                loaded(d,d,jobs,{1})
            with self.assertRaises(RuntimeError):
                loaded(d,d,jobs*2,{1,3})


if __name__ == "__main__":
    unittest.main()
