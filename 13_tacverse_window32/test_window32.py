"""使用合成窗口在 CPU 检查裁剪、标签、推理视图和配对统计。"""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

import centered as c
from evaluate_windows import bootstrap
from train_window32 import Windows


class WindowTests(unittest.TestCase):
    def test_crop_only_needs_background_center(self):
        sample=Windows.__new__(Windows)
        sample.frames=torch.arange(2*320*240*6,dtype=torch.int64).reshape(2,320,240,6).byte()
        sample.ids=torch.tensor([1,0,1])
        sample.xy=torch.tensor([[0,0],[90,60],[239,319]])
        sample.axis=torch.arange(-16,16)
        indices=torch.tensor([2,0,1])
        result=sample.crop(indices)
        for row,i in enumerate(indices):
            x,y=sample.xy[i].tolist()
            ref=sample.frames[sample.ids[i]].numpy()
            padded=np.pad(ref,((16,16),(16,16),(0,0)),mode='edge')
            np.testing.assert_array_equal(result[row].numpy(),padded[y:y+32,x:x+32])

    def test_views_keep_origin(self):
        model=c.Centered()
        x=torch.zeros((1,32,32,6),dtype=torch.uint8)
        x[:,16,16]=255
        for k in range(8):
            self.assertTrue((model.view(x,k)[0,16,16]==255).all())
            matrix=model.transforms[k]
            torch.testing.assert_close(matrix.T@matrix,torch.eye(2))

    def test_empty_extreme_bin_and_boundary(self):
        y=np.array([[0.,0.],[.5,0.],[2.,0.],[3.,0.],[12.,0.]])
        p=y.copy()
        p[0]=[1.,0.]
        p[-1]=[10.,0.]
        scores,counts=bootstrap(y,p,np.array([0,0,0,1,1]),np.array([[1.,1.],[1.,0.]]))
        self.assertEqual(scores['false_motion'][0],.5)
        self.assertEqual(counts['large'][0],2)
        self.assertEqual(scores['large'][0],1.)
        self.assertEqual(scores['hit1'][0],.5)
        self.assertTrue(np.isnan(scores['epe_gt12'][0]))
        self.assertTrue(np.isnan(scores['large'][1]))

    def test_weight_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'test.pt'
            net=c.Centered().eval()
            net.views=4
            c.save(net,file)
            check=c.load(file,'cpu')
            self.assertEqual(check.views,4)
            x=np.full((2,32,32,6),127,dtype=np.uint8)
            np.testing.assert_allclose(c.predict(net,x),c.predict(check,x),atol=1e-5,rtol=1e-5)


if __name__=='__main__':
    unittest.main()
