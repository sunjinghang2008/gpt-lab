import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from tools.full_budget import train_trajectory,sample_batch


class FullBudgetTests(unittest.TestCase):
    def test_sampling_shift_and_bounds(self):
        data=np.arange(200,dtype=np.uint16)
        x,y=sample_batch(data,100,8,16,np.random.default_rng(0),'cpu')
        torch.testing.assert_close(x[:,1:],y[:,:-1])
        self.assertLess(int(y.max()),100)

    def test_resumed_trajectory_matches_uninterrupted(self):
        cfg={'model':{'vocab_size':16,'block_size':8,'n_layer':1,'n_head':1,'n_embd':8,'dropout':0.0},
             'train':{'lr':.001,'weight_decay':.01,'warmup_steps':2,'grad_clip':1.0}}
        data=np.arange(400,dtype=np.uint16)%16
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            a,b=Path(d)/'a',Path(d)/'b';a.mkdir();b.mkdir()
            train_trajectory(data,300,0,cfg,[2,4],a,'cpu',64,2)
            train_trajectory(data,300,0,cfg,[2,2],b,'cpu',64,2)
            train_trajectory(data,300,0,cfg,[2,4],b,'cpu',64,2)
            x=torch.load(a/'pool300_seed0/step_4.pt',weights_only=False)
            y=torch.load(b/'pool300_seed0/step_4.pt',weights_only=False)
            for k in x['model']:torch.testing.assert_close(x['model'][k],y['model'][k],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
