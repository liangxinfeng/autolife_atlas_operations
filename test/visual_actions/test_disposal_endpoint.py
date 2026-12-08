import unittest

import numpy as np

from autolife_atlas_operations.disposal_endpoint import release_pose,select_release,verify_release


class DisposalEndpointTest(unittest.TestCase):
    def run_search(self,accepted):
        self.attempts=[]
        def plan(rise,alternate):
            self.attempts.append((rise,alternate))
            if (rise,alternate) not in accepted:
                raise ValueError('所选手臂路径自碰撞：腰与前臂')
            return 'checked trajectory'
        return select_release(plan)

    def test_full_first(self):
        self.assertEqual(self.run_search({(0.,False)}),('checked trajectory',0.,False))
        self.assertEqual(self.attempts,[(0.,False)])

    def test_same_release_alternate_elbow_before_raised_release(self):
        self.assertEqual(self.run_search({(0.,True),(5.,False)})[1:],(0.,True))

    def test_nearest_checked_height(self):
        self.assertEqual(self.run_search({(15.,True),(20.,False)})[1:],(15.,True))

    def test_all_failed_preserves_payload(self):
        with self.assertRaisesRegex(ValueError,'保持持物'):
            self.run_search(set())
        self.assertLessEqual(max(rise for rise,_ in self.attempts),30.)

    def test_nominal_is_checked_without_an_aperture_measurement(self):
        self.assertEqual(self.run_search({(5.,False)})[1:],(5.,False))
        self.assertEqual(self.attempts,[(0.,False),(0.,True),(5.,False)])

    def test_vertical_in_chassis_frame_and_same_orientation(self):
        nominal=np.array([[0.,0.,1.,.46],[1.,0.,0.,-.22],[0.,1.,0.,.53],[0.,0.,0.,1.]])
        raised=release_pose(nominal,15.)
        np.testing.assert_allclose(raised[:3,3]-nominal[:3,3],[0.,0.,.015])
        np.testing.assert_array_equal(raised[:3,:3],nominal[:3,:3])
        verify_release(raised,raised)
        for axis in (0,1,2):
            staged=raised.copy()
            staged[axis,3]+=.014
            with self.assertRaisesRegex(ValueError,'最终松爪'):
                verify_release(staged,raised)
        wrong_angle=raised.copy();wrong_angle[:3,:3]=np.eye(3)
        with self.assertRaisesRegex(ValueError,'最终松爪'):
            verify_release(wrong_angle,raised)

    def test_cancellation_or_missing_reference_does_not_search(self):
        for error in ('已取消物体参照操作','绑定参照无效','碰撞模型缺少连杆'):
            calls=[]
            def plan(*args):
                calls.append(args)
                raise ValueError(error)
            with self.assertRaisesRegex(ValueError,error):
                select_release(plan)
            self.assertEqual(len(calls),1)
