"""抽样、标注顺序和十轮训练计划的回归测试。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from ten_data import sample
from ten_train import gather, schedule, EPOCHS, BATCH


class TenTests(unittest.TestCase):
    def test_fixed_stratification(self):
        groups = {"甲": list(range(24)), "乙": list(range(24,61)), "丙": list(range(61,105))}
        ids, rows = sample(groups)
        self.assertEqual(len(ids),round(105/10))
        self.assertTrue((np.diff(ids)>0).all())
        again, _ = sample(dict(reversed(list(groups.items()))))
        np.testing.assert_array_equal(ids,again)
        for row in rows:
            expected = len(set(ids).intersection(groups[row["task"]]))
            self.assertEqual(row["sample"],expected)
            self.assertLess(abs(expected-row["total"]/10),1)

    def test_packed_order(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            tasks = [dict(files=["a","b"])]
            np.savez(folder/"a.npz",slots=[7,1,6],n=[2,1,1],values=np.repeat([[70],[71],[10],[60]],4,axis=1))
            np.savez(folder/"b.npz",slots=[5,2],n=[1,1],values=np.repeat([[50],[20]],4,axis=1))
            n, points = gather(folder,tasks,[1,2,7])
            np.testing.assert_array_equal(n,[1,1,2])
            np.testing.assert_array_equal(points[:,0],[10,20,70,71])
            with self.assertRaises(RuntimeError):
                gather(folder,tasks,[0,2,7])
            with self.assertRaises(RuntimeError):
                gather(folder,tasks*2,[1,2,7])

    def test_schedule(self):
        total = EPOCHS*len(range(0,40176,BATCH))
        self.assertEqual(total,12560)
        self.assertEqual(40176%BATCH,16)
        rate = np.array([schedule(i,total) for i in range(1,total+1)])
        self.assertAlmostEqual(rate.max(),1.)
        self.assertAlmostEqual(rate[-1],.05)
        self.assertEqual(int(rate.argmax())+1,628)
        self.assertTrue((np.diff(rate[627:])<0).all())


if __name__=="__main__":
    unittest.main()
