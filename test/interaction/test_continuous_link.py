"""Offline contracts for the optional speed link and local return timing."""
import numpy as np
from scipy.interpolate import CubicSpline
from autolife_atlas_operations.vendor_grasp_trajectory import timed_samples, return_speed_limit
from autolife_atlas_operations.transfer_stream import TransferStream


class Path:
    def __init__(self,rng):
        points = np.cumsum(rng.uniform(-8.,8.,size=(rng.integers(3,12),9)),axis=0)
        t = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        self.length = t[-1]
        self.curve = self.at = CubicSpline(t,points,bc_type='natural')


def test_return_limits():
    rng = np.random.default_rng(343)
    for _ in range(128):
        path = Path(rng)
        scale = rng.uniform(.25,1.)
        caps = np.r_[20.,20.,np.full(7,60.)]*scale
        accel = 4*caps*scale
        def block(use):
            return timed_samples(path,caps,accel,lambda s:return_speed_limit(path,s),
                                 single_peak=not use,local_peaks=use,
                                 acceleration_share=.48,return_progress=True)
        before,original,_ = block(False)
        after,new,progress = block(True)
        assert np.all(np.diff(progress)>0)
        assert np.array_equal(before[[0,-1]],after[[0,-1]])
        np.testing.assert_allclose(path.curve(progress),after,atol=1.e-8)
        dt = new/(len(after)-1)
        assert np.max(abs(np.diff(after,axis=0)/dt)/caps)<=1.001
        assert np.max(abs(np.diff(after,n=2,axis=0)/dt**2)/accel)<=1.001
        assert new<=original+.0001


def test_first_write_and_expiry():
    for side in ('left','right'):
        g = side+'_arm'
        ticks = iter([1,20_000_001,80_000_001,100_000_001])
        stream = TransferStream('test',side,lambda:next(ticks))
        for i,expects_velocity in enumerate([False,True,False,False]):
            payload={g+'_target_joints_position':[i*.2]*7,
                     'leg_waist_target_joints_position':[0.,0.,i*.1,0.]}
            stream.attach(payload,g,i!=3)
            rate=payload['atlas_pv1']['velocity']
            assert (rate is not None)==expects_velocity
            if rate:
                np.testing.assert_allclose(rate,[10.]*7+[5.,0.])
        try:
            stream.attach({},'right_arm' if side=='left' else 'left_arm',True)
        except ValueError:
            continue
        raise AssertionError('inactive arm must never receive a velocity')
