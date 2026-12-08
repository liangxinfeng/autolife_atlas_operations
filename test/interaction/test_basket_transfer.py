import unittest
import numpy as np

from autolife_atlas_operations.interaction.basket_transfer import destination


class BasketTransferTest(unittest.TestCase):
    def setUp(self):
        shape = (120, 180)
        self.towel = np.zeros(shape, bool)
        self.towel[60:87, 15:42] = True
        self.basket = np.zeros(shape, bool)
        self.basket[20:78, 85:155] = True
        self.depth = np.full(shape, 1000, np.uint16)
        self.depth[self.towel] = 980
        self.depth[self.basket] = 860
        self.depth[26:72, 91:149] = 950
        self.frame = dict(depth=self.depth, K=np.array([[200.,0,90],[0,200.,60],[0,0,1]]), D=np.zeros(5))
        self.camera = np.diag([1.,-1.,-1.,1.])
        self.camera[2,3] = 1.5

    def plan(self):
        return destination(self.frame,self.camera,dict(depth_scale_m=.001,depth_range_m=(.1,3.)),self.towel,self.basket)['mouth']

    def test_release_uses_rim_when_floor_is_occluded(self):
        reference = self.plan()
        # Contents can be absent from the container mask or hide the entire floor.
        self.basket[26:72, 91:149] = False
        self.depth[26:72, 91:149] = 900
        np.testing.assert_allclose(self.plan(), reference, atol=.003)

    def test_tiny_floor_patch_and_fully_covered_floor(self):
        reference = self.plan()
        self.depth[self.basket] = 860
        for visible_pixels in (3, 0):
            self.depth[45:45+visible_pixels, 110:110+visible_pixels] = 950
            np.testing.assert_allclose(self.plan(), reference, atol=.003)

    def test_missing_cloth_depth(self):
        self.depth[self.towel] = 0
        with self.assertRaisesRegex(ValueError, '无实测深度'):
            self.plan()

    def test_camera_position_and_depth_dropout(self):
        rng = np.random.default_rng(343)
        original = self.depth.copy()
        reference = np.asarray(self.plan())
        for _ in range(48):
            self.depth[:] = original
            self.depth[rng.random(self.depth.shape) < .15] = 0
            self.camera[:3,3] = [*rng.uniform(-.18, .18, 2), 1.5+rng.uniform(-.1,.1)]
            expected = reference+self.camera[:3,3]-[0,0,1.5]
            self.assertLess(np.linalg.norm(self.plan()-expected), .02)

    def test_towel_already_inside(self):
        self.towel[:] = False
        self.towel[44:52,110:125] = True
        self.basket[self.towel] = False
        with self.assertRaisesRegex(ValueError, '已在容器开口'):
            self.plan()


class TransferTimingTest(unittest.TestCase):
    def test_straight_phase_keeps_jaw_events_and_elbow_bend(self):
        from autolife_atlas_operations.interaction.transfer_trajectory import execution_knots
        values = [(1,'open'),(2,None),(3,None),(4,'close'),(8,None),(3,'hold'),(1,'open')]
        points = [dict(gripper=jaw,joints_deg={'elbow':v}) for v,jaw in values]
        self.assertEqual(list(execution_knots(points)), [points[i] for i in (0,3,4,5,6)])

    def test_reset_follows_release_and_withdraw_on_either_side(self):
        
        from test.teaching.test_teaching import pose
        from autolife_atlas_operations.interaction.transfer_trajectory import execution_record
        from control_center_joint_control.joint_definitions import group_joint_names
        for side in ('left','right'):
            arm_names = group_joint_names(side+'_arm')
            joint = arm_names[0]
            source = pose()
            jaw = 'Joint_'+side.title()+'_Gripper'
            points = [dict(gripper=g,joints_deg={joint:angle,'Joint_Waist_Yaw':angle/2})
                      for g,angle in [('open',5),('close',10),('hold',15),('hold',20),('open',21),('open',18)]]
            route = dict(arm=side,source=source,keyframes=points,closing=220.)
            cfg = dict(gripper_open_deg=10, initial_pose_deg={side+'_arm':[3.]*len(arm_names)})
            for saved in (False,True):
                if saved:cfg['workspace_reset_joints']={**source,joint:7.,'Joint_Waist_Yaw':4.}
                record=execution_record(route,cfg)
                rows=[r['joints_deg'] for r in record['keyframes']]
                self.assertEqual([r[jaw] for r in rows],[10,10,220,220,220,10,10,10])
                self.assertEqual(rows[-2][joint],18)
                self.assertEqual(rows[-1][joint],7. if saved else 3.)
                self.assertEqual(rows[-1]['Joint_Waist_Yaw'],4. if saved else source['Joint_Waist_Yaw'])
                for name in set(source)-{joint,'Joint_Waist_Yaw',jaw}:
                    self.assertEqual(rows[-1][name],source[name])


class SemanticTransferTest(unittest.TestCase):
    def test_open_vocabulary_and_modifiers(self):
        from autolife_atlas_operations.interaction.basket_transfer import transfer_objects
        for instruction, expected in [('毛巾入篮',('毛巾','篮子')),('垃圾入篮',('垃圾','篮子')),
                                      ('请帮我把靠窗的小水瓶放进蓝色篮子里面。',('靠窗的小水瓶','蓝色篮子')),
                                      ('将皂盒放到收纳筐里',('皂盒','收纳筐'))]:
            self.assertEqual(transfer_objects(instruction),expected)
        for instruction in ('打开抽屉','不要把毛巾放进篮子','毛巾入篮然后打开门'):
            with self.assertRaises(ValueError):
                transfer_objects(instruction)
