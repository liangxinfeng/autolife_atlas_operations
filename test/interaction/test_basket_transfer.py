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

    def test_visual_landing_keeps_the_rim_reference_and_central_alternative(self):
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        mouth=self.plan()
        site=[[102.,38.],[104.,38.]]
        result=destination(self.frame,self.camera,cfg,self.towel,self.basket,release_sites=[site])
        np.testing.assert_allclose(result['mouth'],mouth)
        preferred,alternate=result['landings']
        self.assertGreater(np.linalg.norm(preferred-mouth),.02)
        np.testing.assert_allclose(alternate,mouth)

    def test_table_release_uses_measured_free_patch(self):
        from autolife_atlas_operations.interaction.table_transfer import release_geometry
        from autolife_atlas_operations.demo_config import DEFAULTS
        table=np.ones_like(self.towel)
        source=np.zeros_like(table);source[48:95,3:57]=True
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        g=release_geometry(self.frame,self.camera,cfg,self.towel,table,source,DEFAULTS)
        self.assertGreater(len(g['landings']),0)
        for p in g['landings']:
            self.assertAlmostEqual(p[2],.5,places=3)
            self.assertFalse(-.43<p[0]<-.16 and -.18<p[1]<.06)
        result=destination(self.frame,self.camera,cfg,self.towel,table,table_geometry=g)
        self.assertTrue(result['surface_release'])
        with self.assertRaises(ValueError):
            release_geometry(self.frame,self.camera,cfg,self.towel,self.towel,source,DEFAULTS)

    def test_elongated_item_prefers_clear_support_independent_of_heading(self):
        from autolife_atlas_operations.interaction.table_transfer import release_geometry
        from autolife_atlas_operations.demo_config import DEFAULTS
        item=np.zeros_like(self.towel);item[12:18,20:72]=True
        table=np.zeros_like(item);table[80:108,40:155]=True
        depth=np.full_like(self.depth,1000);depth[item]=980
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        solve=lambda mask:release_geometry(dict(self.frame,depth=depth),self.camera,cfg,item,mask,None,DEFAULTS)
        result=solve(table)
        self.assertTrue(len(result['landings'])>0)
        cross=np.zeros_like(item);cross[40:119,120:142]=True
        for p in solve(cross)['landings']:
            self.assertAlmostEqual(p[2],.5,places=3)
        with self.assertRaises(ValueError):solve(np.zeros_like(cross))

    def test_source_grounding_requires_separate_item_and_holder(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_request as tr
        im=np.zeros((48,64,3),np.uint8)
        for holder,valid in [([100,120,800,820],True), (None,False), ([200,220,400,450],False)]:
            replies=[(json.dumps({'bbox_2d':[200,220,400,450]}),'stop'),(json.dumps({'盛它的容器':holder}),'stop')]
            with patch.object(tr,'ask',side_effect=replies):
                item,source=tr.grounded_contents(Mock(),im,'物品','指定容器')
                self.assertEqual(item is not None and source is not None,valid)

    def test_a_misclassified_surface_cannot_dispatch_earlier_steps(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import task_semantics as sem
        item=dict(结果='容器内',物品='钢笔',来源容器='',目的地='笔筒',件数=1,部位='',未支持要求='')
        surface=dict(item,结果='支撑面上',物品='围巾',目的地='椅背')
        replies=[(json.dumps(dict(保留=[],动作=[item,surface])),'stop'),('{"类别":"丙"}','stop')]
        with patch.object(sem,'ask',side_effect=[*replies,('把围巾搭上椅背','stop'),*replies]):
            with self.assertRaises(sem.InstructionError):sem.interpret(Mock(),'先收好钢笔，再把围巾搭上椅背')

    def test_repeated_class_uses_literal_instance_references(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import task_semantics as sem
        from autolife_atlas_operations.interaction.transfer_request import interchangeable
        command='把一个竹筐里的围巾，放到另外一个竹筐里'
        row=dict(结果='容器内',物品='围巾',来源容器='竹筐',目的地='竹筐',件数=1,部位='',未支持要求='')
        draft=json.dumps(dict(保留=[],动作=[row]))
        quoted=dict(来源='一个竹筐里的围巾',接收='另外一个竹筐里',关系='不同')
        with patch.object(sem,'ask',side_effect=[(draft,'stop'),(json.dumps(quoted),'stop'),('{"一致":true,"差异":""}','stop')]):
            step=sem.interpret(Mock(),command)[0]
        self.assertEqual((step['origin'],step['destination']),('一个竹筐','另外一个竹筐'))
        self.assertTrue(interchangeable(step))
        for evidence,exc in [(dict(quoted,关系='同一'),sem.InstructionError),(dict(quoted,接收='红筐'),ValueError)]:
            with patch.object(sem,'ask',return_value=(json.dumps(evidence),'stop')),self.assertRaises(exc):
                sem.resolve_container_pair(Mock(),command,row.copy(),0)

    def test_relation_selects_executor_independently_of_surface_name(self):
        from autolife_atlas_operations.interaction.task_semantics import compile_plan,InstructionError
        step=dict(结果='支撑面上',物品='毛巾',来源容器='筐',目的地='客厅靠窗的矮几',件数=1,部位='',未支持要求='')
        self.assertEqual(compile_plan(dict(保留=[],动作=[step]))[0]['goal'],'on')
        with self.assertRaisesRegex(InstructionError,'搭挂'):
            compile_plan(dict(保留=[],动作=[step,dict(step,结果='其他',未支持要求='搭挂')]))

    def test_table_source_is_not_inferred_from_table_overlap(self):
        from unittest.mock import patch,Mock
        import json
        from autolife_atlas_operations.interaction import table_transfer as tt
        p=dict(select='毛巾',origin='篮子',destination='桌面',goal='on',count=1,exclude='')
        f=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        packet={'桌面框':[5,10,970,995],'来源框':[100,120,480,710]}
        for support,box,found in [('来源容器内',[150,180,420,620],True),('来源容器内',[630,750,700,900],False),
                                  ('直接在桌面',[630,750,700,900],False),('不确定',[150,180,420,620],False)]:
            packet['物品']=[{'名称':'毛巾','框':box,'承托':support}]
            with patch.object(tt,'ask',return_value=(json.dumps(packet),'stop')), patch.object(tt,'grounded_contents',return_value=(None,None)) as check:
                row,anchor,_=tt.survey_table(Mock(),f,np.eye(4),cfg,p,[])
                self.assertEqual(check.call_count,int(not found and support!='直接在桌面'))
                self.assertEqual(row is not None,found)
                if not found:self.assertIsNone(anchor)
        packet['物品'][0]['承托']='直接在桌面'
        with patch.object(tt,'ask',return_value=(json.dumps(packet),'stop')):
            row,anchor,_=tt.survey_table(Mock(),f,np.eye(4),cfg,dict(p,origin=''),[])
            self.assertIsNone(row);self.assertTrue(anchor['already_inside'])

    def test_wrong_or_missing_source_rechecks_same_item_and_returns_verified_basket(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import table_transfer as tt,transfer_request as tr
        phase=dict(select='毛巾',origin='篮子',destination='桌面',goal='on',count=1,exclude='')
        frame=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        cfg=dict(depth_range_m=(.1,3.),depth_scale_m=.001)
        item=[594,588,737,780];table=[227,252,763,998];right=[514,333,797,848]
        for source in ([308,300,505,735],None):
            packet=dict(桌面框=table,来源框=source,物品=[dict(名称=n,框=item,承托='来源容器内') for n in ('毛巾','其他物品')])
            for answer in (right,table,None):
                with patch.object(tt,'ask',return_value=(json.dumps(packet),'stop')), patch.object(
                        tr,'ask',side_effect=[(json.dumps({'bbox_2d':item}),'stop'),(json.dumps({'盛它的容器':answer}),'stop')]) as check:
                    row,_,_=tt.survey_table(Mock(),frame,np.eye(4),cfg,phase,[])
                    self.assertEqual(check.call_count,2)
                    self.assertEqual(row is not None,answer==right)
                    if row:
                        np.testing.assert_allclose(row['item'],np.array(item)/1000)
                        np.testing.assert_allclose(row['origin'],np.array(right)/1000)
                        np.testing.assert_allclose(row['container'],np.array(table)/1000)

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

    def test_rim_grip_release_centres_payload(self):
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        contact=np.array([-.32,.05,.98])
        common=self.frame,self.camera,cfg,self.towel,self.basket
        d=destination(*common,holder_contact=contact)
        shift=np.array([.021,-.007,0])
        e=destination(*common,holder_contact=contact+shift)
        np.testing.assert_allclose(d['mouth'],e['mouth'])
        np.testing.assert_allclose(d['payload_xy_from_grip']-e['payload_xy_from_grip'],[.021,.007])
        self.assertIsNone(destination(*common)['payload_xy_from_grip'])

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


    def test_only_connected_exterior_of_crossing_cloth_can_be_picked(self):
        from autolife_atlas_operations.interaction.basket_transfer import exterior_patch,measured_rim,surface
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        _,cloud=surface(self.basket,self.frame,self.camera,cfg)
        rim,mouth=measured_rim(cloud)
        goal=dict(rim=rim.tolist(),mouth=mouth.tolist())
        for span,works in [(slice(67,111),True),(slice(103,120),False),(slice(30,65),False)]:
            mask=np.zeros_like(self.basket)
            mask[49:64,span]=True
            layers=[dict(mask=mask),dict(mask=self.basket)]
            if works:
                contact=exterior_patch(self.frame,self.camera,cfg,layers,goal)
                measured=contact@self.camera[:3,:3].T+self.camera[:3,3]
                # Contact may be near the edge of the patch; compare against the
                # original segmented surface rather than the twice-eroded mask.
                _,original=surface(mask,self.frame,self.camera,cfg)
                self.assertLess(np.min(np.linalg.norm(original-measured,axis=1)),1e-7)
                self.assertTrue(layers[0]['mask'].any())
                self.assertLess(np.where(layers[0]['mask'])[1].max(),85)
                with self.assertRaises(ValueError):
                    exterior_patch(self.frame,self.camera,cfg,layers,dict(goal,mouth=(mouth+[.2,0,0]).tolist()))
            else:
                with self.assertRaises(ValueError):exterior_patch(self.frame,self.camera,cfg,layers,goal)

    def test_foreground_edge_does_not_expand_receiver(self):
        from autolife_atlas_operations.interaction.basket_transfer import receiver_surface
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        item=np.zeros_like(self.towel)
        item[40:70,54:85]=True
        self.depth[40:70,85:88]=660
        uv,points=receiver_surface(self.basket,self.frame,self.camera,cfg,item)
        self.assertGreater(len(points),2500)
        self.assertLess(np.max(points[:,2]),.80)
        item[:]=False
        item[41:63,106:122]=True
        self.basket[item]=False
        with self.assertRaisesRegex(ValueError,'已在容器开口'):
            destination(self.frame,self.camera,cfg,item,self.basket,'shell')

    def test_outside_retry_corrects_a_coarse_box_only_for_the_same_item(self):
        from autolife_atlas_operations.interaction.basket_transfer import exterior_patch,measured_rim,surface
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        _,wall=surface(self.basket,self.frame,self.camera,cfg)
        rim,mouth=measured_rim(wall)
        boxes=np.array([[15,60,42,87],[85,20,155,78]])
        layers=[dict(mask=m,box=b) for m,b in zip((self.towel,self.basket),boxes)]
        item,container=(boxes/[180,120,180,120]).tolist()
        anchor=dict(box=item,xyz=None,camera=self.camera.tolist())
        wrong=[.42,.8,.5,1.]
        goal=dict(outside=True,source_anchor=anchor,observed_boxes=[wrong,container],rim=rim,mouth=mouth)
        self.assertIsNone(exterior_patch(self.frame,self.camera,cfg,layers,goal))
        for changed in [dict(outside=False),dict(source_anchor=dict(anchor,box=wrong)),dict(observed_boxes=[item,wrong])]:
            with self.subTest(change=changed),self.assertRaisesRegex(ValueError,'对应区域'):
                exterior_patch(self.frame,self.camera,cfg,layers,dict(goal,**changed))

    def test_towel_already_inside(self):
        self.towel[:] = False
        self.towel[44:52,110:125] = True
        self.basket[self.towel] = False
        with self.assertRaisesRegex(ValueError, '已在容器开口'):
            self.plan()

    def test_high_handle_does_not_shrink_container_to_handle_width(self):
        # The highest points all come from a raised strip at the left end.
        self.depth[20:78,85:99]=650
        self.towel[:]=False
        self.towel[47:58,121:134]=True
        self.basket[self.towel]=False
        with self.assertRaisesRegex(ValueError,'已在容器开口'):self.plan()
        self.towel[:]=False
        self.towel[80:96,110:130]=True
        self.assertTrue(np.isfinite(self.plan()).all())

    def test_retry_uses_whole_item_outside_and_only_exposed_contact_at_the_rim(self):
        from autolife_atlas_operations.interaction.basket_transfer import exterior_patch,measured_rim,surface
        cfg=dict(depth_scale_m=.001,depth_range_m=(.1,3.))
        _,cloud=surface(self.basket,self.frame,self.camera,cfg)
        rim,mouth=measured_rim(cloud)
        for name,grip in [('纸团','pinch'),('折叠包装','pinch'),('水瓶','body'),('未登记的硬物','body'),('薄壁容器','shell')]:
            for x0,x1,relation in [(26,61,'完全在外'),(67,111,'部分在内部分在外')]:
                with self.subTest(name=name,relation=relation):
                    mask=np.zeros_like(self.basket);mask[49:65,x0:x1]=True
                    boxes=np.array([[x0,49,x1,65],[85,20,155,78]])
                    layers=[dict(mask=m,box=b) for m,b in zip((mask,self.basket),boxes)]
                    goal=dict(item=name,grip=grip,rim=rim,mouth=mouth,
                              observed_boxes=(boxes/[180,120,180,120]).tolist())
                    contact=exterior_patch(self.frame,self.camera,cfg,layers,goal)
                    if relation=='完全在外':
                        self.assertIsNone(contact);self.assertIs(layers[0]['mask'],mask)
                    else:
                        self.assertTrue(np.isfinite(contact).all())
                        self.assertLess(np.where(layers[0]['mask'])[1].max(),85)
                    pick=layers[0]
                    dest=destination(self.frame,self.camera,cfg,pick['mask'],self.basket,grip,pick.get('body_mask'))
                    self.assertEqual(dest['body_xy'] is not None,grip in ('body','shell'))
                    goal['observed_boxes'][0]=[.8,.8,.9,.9]
                    with self.assertRaisesRegex(ValueError,'对应区域'):
                        exterior_patch(self.frame,self.camera,cfg,layers,goal)


class TransferRoutingTest(unittest.TestCase):
    def test_shape_retaining_shell_enters_open_then_lifts_straight(self):
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_trajectory as tr
        pick=np.array([.4,.1,.12])
        points=np.array([[.4,.07],[.4,.13]]*20)
        basket=dict(mouth=np.array([.54,.1,.23]),bottom=.07,grip='shell',body_xy=points,
                    hull=np.array([[.46,0],[.65,0],[.65,.2],[.46,.2]],np.float32))
        c=dict(T_wrist_tool_quat_xyzw=[0.,0.,0.,1.],target_offset_torso_mm=[0.,0.,0.])
        pool=Mock()
        pool.fk.fk.return_value=np.eye(4)
        pool.arm_config.return_value=(c,np.zeros(3))
        planner=pool.native_planner.return_value
        planner.names=['joint']
        planner.solve.return_value={'joint':0}
        for arm,margin in [('left',50.),('right',3.)]:
            with (self.subTest(arm=arm),patch.object(tr,'execution_record',return_value={}) as record,
                  patch.object(tr,'check_execution'),patch.object(tr,'closing_command',return_value={'target_deg':160}) as close):
                side,_,path=tr.basket_route({'joint':0},{},pool,[arm],lambda a:(pick,basket),margin,lambda:False)
                self.assertEqual(side,arm)
                np.testing.assert_allclose(path[1]-path[0],[.09,0,0],atol=1.e-8)
                np.testing.assert_allclose(path[2][:2],path[1][:2])
                self.assertTrue(record.call_args.args[0]['overhead'])
                self.assertAlmostEqual(close.call_args.args[0],.06)
                self.assertAlmostEqual(close.call_args.args[1],min(4.8,margin))


    def test_other_free_arm_runs_after_first_candidate_or_grasp_point_fails(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        import sys
        from autolife_atlas_operations.interaction import transfer_trajectory as trajectory
        mouth=np.array([.45,.2,.25])
        pick=np.array([.3,.1,.12])
        basket=dict(mouth=mouth,hull=np.array([[[.4,.1]],[[.6,.1]],[[.5,.3]]],np.float32),
                    grip='pinch',bottom=.10)
        config=dict(T_wrist_tool_quat_xyzw=[0.,0.,0.,1.],target_offset_torso_mm=[0.,0.,0.])
        for unavailable in (False,True):
            attempts=[]
            def target(side):
                if unavailable and side=='left':raise ValueError('缺少该侧抓点')
                return pick,basket
            pool=Mock()
            pool.fk.fk.return_value=np.eye(4)
            pool.arm_config.side_effect=lambda side,cfg:(dict(config,side=side),np.zeros(3))
            def native(cfg,control):
                side=cfg['side'];planner=Mock(names=['joint'])
                def solve(previous,tcp,point,rotation):
                    attempts.append((side,control.phase))
                    if side=='left':raise ValueError('这个姿态不可达')
                    if control.phase=='放置':self.assertGreater(previous['joint'],1)
                    return {'joint':previous['joint']+1}
                planner.solve.side_effect=solve
                return planner
            pool.native_planner.side_effect=native
            vendor={'autolife_atlas_operations.vendor_grasp_planning':SimpleNamespace(BASE='base',TORSO='torso')}
            with (patch.dict(sys.modules,vendor),
                  patch.object(trajectory,'execution_record',return_value={}),
                  patch.object(trajectory,'check_execution') as check,
                  patch.object(trajectory,'closing_command',return_value={'target_deg':230})):
                arm,_,points=trajectory.basket_route({'joint':0},{},pool,['left','right'],target,5,lambda:False)
            self.assertEqual(arm,'right')
            self.assertEqual(sum(side=='left' for side,_ in attempts),0 if unavailable else 1)
            self.assertEqual(len(points),6)
            self.assertIn(('right','放置'),attempts)
            check.assert_called_once()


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
            overhead=execution_record(dict(route,overhead=True),cfg)['keyframes']
            before,after=(overhead[k]['joints_deg'] for k in (2,3))
            self.assertEqual((before[jaw],after[jaw]),(10.,220.))
            self.assertEqual({n:v for n,v in before.items() if n!=jaw},
                             {n:v for n,v in after.items() if n!=jaw})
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

    def test_local_clock_preserves_path_jaw_events_and_motion_limits(self):
        from test.teaching.test_teaching import pose
        from control_center_joint_control.joint_definitions import GROUP_ORDER
        from autolife_atlas_operations.teaching_motion import limits
        from autolife_atlas_operations.teaching_trajectory import evaluate, evaluate_path, plan

        source=pose()
        shoulder='Joint_Left_Shoulder_Inner'
        elbow='Joint_Left_Elbow'
        jaw='Joint_Left_Gripper'
        source.update({shoulder:38.,elbow:-108.,jaw:10.})
        positions=[(-5.,-92.,10.),(-50.,-61.,205.),(-48.,-48.,205.),
                   (-42.,-73.,10.),(-39.,-74.,10.),(38.,-108.,10.)]
        record=dict(groups=list(GROUP_ORDER),loop_count=1,speed_percent=150,transfer_arm='left',
                    keyframes=[dict(joints_deg={**source,shoulder:a,elbow:b,jaw:c},
                                    transition_sec=.32,hold_sec=0.,easing='smooth')
                               for a,b,c in positions])
        slow,old,old_phases=plan(record,source,None,local_timing=False)
        fast,segments,phases=plan(record,source,None)
        self.assertEqual(phases,old_phases)
        self.assertTrue(any('path_time' in segment for segment in segments))
        self.assertLess(sum(s['seconds'] for s in segments),sum(s['seconds'] for s in old))
        for i,(before,after) in enumerate(zip(old,segments)):
            self.assertEqual(slow['keyframes'][i]['hold_sec'],fast['keyframes'][i]['hold_sec'])
            self.assertEqual(slow['keyframes'][i]['joints_deg'],fast['keyframes'][i]['joints_deg'])
            np.testing.assert_array_equal(before['coefficients'],after['coefficients'])
            np.testing.assert_array_equal(before['reverse_coefficients'],after['reverse_coefficients'])
            if not after['hold_grippers']:
                self.assertEqual(before['seconds'],after['seconds'])
            if 'path_time' in after:
                time_map=after['path_time']
                for u in np.linspace(0.,1.,51):
                    actual=evaluate(after,time_map.progress(float(u)))
                    expected=evaluate_path(before,u)
                    np.testing.assert_allclose(list(actual.values()),list(expected.values()),atol=1e-7)
                    for order in (1,2,3):
                        derivative=evaluate(after,float(u),order)
                        self.assertTrue(all(abs(v)<=limits(n)[order-1]*1.50001 for n,v in derivative.items()))
            if i+1<len(segments):
                for order in (1,2):
                    np.testing.assert_allclose(list(evaluate(after,1.,order).values()),
                                               list(evaluate(segments[i+1],0.,order).values()),atol=1e-7)




def test_generic_pickup_is_not_an_instruction_to_invert_a_vessel():
    from autolife_atlas_operations.interaction.task_semantics import _requires_inversion,_separate_roles
    for sentence in ('盒中物品都拿出来放桌上','不要把篮子倒过来，逐件取出','把装着瓶子的篮子放在桌面'):
        assert not _requires_inversion(sentence)
    assert _requires_inversion('把豆子倒进碗里')
    row=dict(物品='收纳盒里的小工具',来源容器='左边的收纳盒')
    _separate_roles(row)
    assert row['物品']=='小工具'


def test_table_location_prefers_free_interior_but_keeps_accessible_alternatives():
    from autolife_atlas_operations.interaction.table_transfer import ranked_landings
    x,y=np.mgrid[-60:61,-45:46]
    points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]*.005
    table=dict(minimum=points.min(0),maximum=points.max(0))
    for side in [-1,1]:
        pick=np.array([.29*side,.19])
        options=ranked_landings(points,table,[],pick)
        assert np.linalg.norm(options[0][:2])<.01 and len(options)==4
        assert min(np.linalg.norm(p[:2]-pick) for p in options)<.17
        blocked=np.linalg.norm(points[:,:2],axis=1)<.085
        other=ranked_landings(points[~blocked],table,points[blocked],pick)
        assert all(np.linalg.norm(p[:2])>.085 for p in other)


def test_surface_relation_needs_the_right_observed_support():
    from autolife_atlas_operations.interaction import table_transfer as t
    import json
    from unittest.mock import patch
    goal=dict(item='毛巾',container='矮几',endpoint='local',phase={'origin':'筐'},receiver_box=[.1,.1,.6,.9])
    reply=dict(物品框=[200,300,420,550],承托面框=[100,100,610,900],当前承托='指定平面')
    for variant,expected in [({},'achieved'),({'物品框':None},'unknown'),({'承托面框':[610,100,920,890]},'unknown'),
                             ({'当前承托':'原容器'},'correctable'),({'当前承托':'其他'},'unknown')]:
        with patch.object(t,'ask',return_value=(json.dumps(dict(reply,**variant)),'stop')):
            assert t.assess_table(goal,b'image',{})==expected


def test_source_is_context_not_a_pickup():
    from autolife_atlas_operations.interaction import table_transfer as t
    import json
    from unittest.mock import Mock,patch
    holder=[200,150,680,610]
    reply=dict(来源框=holder,桌面框=[10,60,930,990],物品=[dict(名称='收纳盒',框=holder,承托='来源容器内'),
                         dict(名称='蓝毛巾',框=[260,180,510,500],承托='来源容器内')])
    phase=dict(origin='收纳盒',select='东西',destination='桌面',count=0)
    frame=dict(image=np.zeros((60,100,3),np.uint8),depth=np.zeros((60,100),np.uint16))
    with patch.object(t,'ask',return_value=(json.dumps(reply),'stop')):
        item,_,_=t.survey_table(Mock(),frame,np.eye(4),dict(depth_scale_m=.001,depth_range_m=(.1,2.)),phase,[])
        assert item['item_name']==item['verify_name']=='蓝毛巾'

class SemanticTransferTest(unittest.TestCase):
    def test_inside_instance_does_not_hide_same_named_object_outside(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_request as req
        basket=[200,200,600,650]
        def row(box):
            return dict(item=box,item_name='杯子',container=basket,container_name='筐',support='容器内')
        frame=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        phase=dict(select='杯子',exclude='',destination='筐',count=0)
        for rows,outside in [([row([250,310,330,500])],False),
                             ([row([250,310,330,500]),row([570,600,710,810])],True)]:
            with patch.object(req,'ask',return_value=(json.dumps(dict(items=rows,status='ok',reason='')),'stop')):
                picked,_,_=req.survey(Mock(),frame,np.eye(4),dict(depth_range_m=(.1,3.),depth_scale_m=.001),'收进筐',phase,[])
                self.assertEqual(picked is not None,outside)
                if picked:self.assertAlmostEqual(picked['item'][0],.57)

    def test_source_table_can_surround_the_receiving_basket(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_request as req
        f=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        for origin,kind in [('工作台','承托面'),('桌子','容器')]:
            p=dict(select='毛巾',exclude='',origin=origin,destination='篮子',count=1)
            for box,outside in [([65,300,150,525],True),([360,400,640,600],False)]:
                reply=dict(source_kind=kind,source_receptacle=[30,80,990,980],receiving_receptacle=[185,105,980,960],
                           receiving_name='篮子',pickups=[dict(name='毛巾',bbox_2d=box)],status='ok')
                with patch.object(req,'ask',return_value=(json.dumps(reply),'stop')):
                    candidate,_,_=req.survey(Mock(),f,np.eye(4),dict(depth_range_m=(.1,3.),depth_scale_m=.001),'收好毛巾',p,[])
                self.assertEqual(candidate is not None,outside)
                if candidate:self.assertNotIn('origin',candidate)

    def test_language_checks_coverage_and_preserves_each_object(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import task_semantics as req
        from autolife_atlas_operations.interaction.transfer_request import live_phase
        instruction='毛巾和水瓶放到左筐，再把毛巾转到右筐，保留房卡'
        def row(item,origin,dest):
            return dict(结果='容器内',物品=item,来源容器=origin,目的地=dest,件数=1,部位='',未支持要求='')
        rows=[row('毛巾','','左筐'),row('水瓶','','左筐'),row('毛巾','左筐','右筐')]
        def reply(data):return json.dumps(data,ensure_ascii=False),'stop'
        correct=reply({'保留':['房卡'],'动作':rows})
        accepted=reply(dict(一致=True,差异='',容器关系=[dict(拿起本体='-',从中取出=o,放入=d) for o,d in [('-','A'),('-','A'),('A','B')]]))
        for first in ([reply({'steps':[]})],
                      [reply({'动作':rows[:1],'保留':[]}),reply(dict(一致=False,差异='遗漏水瓶'))]):
            with patch.object(req,'protected_items',return_value=['房卡']),patch.object(req,'ask',side_effect=[*first,('将相应物品依次移入指定筐','stop'),correct,accepted]) as ask:
                plan=req.interpret(Mock(),instruction)
                self.assertEqual([s['select'] for s in plan],['毛巾','水瓶','毛巾'])
                self.assertEqual(live_phase(plan,2)['refs'],{'origin':2,'destination':-2})
                self.assertTrue(all(s['exclude']=='房卡' for s in plan))
                self.assertIn(instruction,ask.call_args_list[-1].args[1])

    def test_empty_invalid_and_unsupported_do_not_dispatch_partial_plan(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import task_semantics as req
        for raw in ['{}','无','{"保留":[],"动作":[]}','{"保留":[],"动作":[{}]}']:
            with patch.object(req,'ask',return_value=(raw,'stop')) as ask:
                with self.assertRaises(req.InstructionError):req.interpret(Mock(),'检查')
                self.assertEqual(ask.call_count,3)
        row=dict(结果='其他',物品='柜门',来源容器='',目的地='',件数=1,部位='',未支持要求='拉开')
        with patch.object(req,'ask',return_value=(json.dumps(dict(保留=[],动作=[row])),'stop')):
            with self.assertRaises(req.InstructionError):req.interpret(Mock(),'拉开柜门再装杯子')

    def test_relation_is_bound_to_instances_not_object_names(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_request as req
        frame=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        phase=dict(select='垫片',exclude='',origin='当前托盘',destination='另一个托盘',count=1)
        origin=[40,100,420,800]; dest=[520,100,980,850]
        for role,box,target,expected in [
                ('at_source',[120,220,290,500],dest,'pick'),
                ('at_destination',[600,250,800,520],dest,'done'),
                ('at_source',[120,220,290,500],origin,'uncertain'),
                ('unknown',[425,220,495,500],dest,'uncertain')]:
            row=dict(item_name='垫片',item=box,origin=origin,container=target,
                     container_name='托盘',relation=role,support='容器内')
            reply=dict(pickups=[dict(name='垫片',bbox_2d=box)],source_receptacle=origin,receiving_receptacle=target,receiving_name='托盘',status='ok')
            with self.subTest(role=role,target=target),patch.object(req,'ask',return_value=(json.dumps(reply),'stop')):
                item,anchor,note=req.survey(Mock(),frame,np.eye(4),dict(depth_range_m=(.1,3.),depth_scale_m=.001),'换盘',phase,[])
                self.assertEqual('pick' if item else 'done' if anchor else 'uncertain',expected)
                if expected=='uncertain':self.assertTrue(note)

    def test_repeat_relative_transfer_rebinds_only_between_runs(self):
        import json
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import transfer_request as req
        left=[80,200,420,850];right=[560,200,900,850]
        f=dict(image=np.zeros((80,80,3),np.uint8),depth=np.zeros((80,80),np.uint16))
        cfg=dict(depth_range_m=(.1,3.),depth_scale_m=.001);cam=np.eye(4)
        phase=dict(select='毛巾',exclude='',origin='篮子',destination='另外一个篮子',count=1)
        def inspect(item,history=()):
            packet=dict(pickups=[dict(name='毛巾',bbox_2d=item)],source_receptacle=left,
                        receiving_receptacle=right,receiving_name='篮子',status='ok')
            with patch.object(req,'ask',return_value=(json.dumps(packet),'stop')):
                return req.survey(Mock(),f,cam,cfg,'将一个篮子里的毛巾放到另外一个篮子',phase,history)
        a,ref,_=inspect([110,300,300,700])
        np.testing.assert_allclose(a['container'],np.array(right)/1000)
        ref.update(placed=True,destination=req.remember(a['container'],f,cam,cfg))
        b,_,_=inspect([600,300,800,700],[ref])
        self.assertIsNone(b)  # same stage does not undo its own placement
        c,_,_=inspect([600,300,800,700])
        np.testing.assert_allclose(c['container'],np.array(left)/1000)
        np.testing.assert_allclose(c['origin'],np.array(right)/1000)
        phase.update(origin='左边篮子')
        d,done,_=inspect([600,300,800,700])
        self.assertIsNone(d);self.assertTrue(done['already_inside'])

    def test_next_phase_rebinds_moved_holder_and_its_contents(self):
        import json
        from unittest.mock import patch,Mock
        from autolife_atlas_operations.interaction import transfer_request as req
        first=dict(select='布',destination='筐',goal='inside')
        for role in ('receiver_as_pickup','receiver_as_origin'):
            phase=req.live_phase([first,dict(select='筐' if role.endswith('pickup') else '布',
                destination='另一个筐',source=role,count=1,exclude='')],1)
            for left in (True,False):
                a,b=[60,100,400,800],[550,100,930,800]
                src,dst=(a,b) if left else (b,a)
                cloth=[src[0]+40,200,src[2]-40,680]
                packet=dict(装内容物的容器框=src,接收容器框=dst)
                f=dict(image=np.zeros((50,80,3),np.uint8),depth=np.zeros((50,80),np.uint16))
                with patch.object(req,'ask',side_effect=[(json.dumps(packet),'stop'),(json.dumps(dict(bbox_2d=cloth)),'stop')]):
                    row,_,_=req.survey(Mock(),f,np.eye(4),dict(depth_scale_m=.001,depth_range_m=(.1,3.)),'转移',phase,[])
                np.testing.assert_allclose(row['item'],np.array(src if phase['move_holder'] else cloth)/1000)
                np.testing.assert_allclose(row['container'],np.array(dst)/1000)
        same=req.live_phase([first,dict(select='橡皮',destination='筐',source='receiver_as_pickup')],1)
        self.assertIn('布',same['destination'])
        self.assertFalse(same.get('move_holder'))

    def test_open_vocabulary_and_modifiers(self):
        from autolife_atlas_operations.interaction.basket_transfer import transfer_objects
        for instruction, expected in [('毛巾入篮',('毛巾','篮子')),('垃圾入篮',('垃圾','篮子')),
                                      ('请帮我把靠窗的小水瓶放进蓝色篮子里面。',('靠窗的小水瓶','蓝色篮子')),
                                      ('将皂盒放到收纳筐里',('皂盒','收纳筐'))]:
            self.assertEqual(transfer_objects(instruction),expected)
        for instruction in ('打开抽屉','不要把毛巾放进篮子','毛巾入篮然后打开门'):
            with self.assertRaises(ValueError):
                transfer_objects(instruction)


class InteractionHandoffTest(unittest.TestCase):
    def test_returns_first_good_pair_without_fixed_delay(self):
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.robot import interaction_observation,PosePairPending
        for ids in ([1],[1,1,2,3]):
            with self.subTest(ids=ids):
                frames=[dict(frame_id=i) for i in ids]
                snapshot=Mock(side_effect=frames)
                transform=Mock(side_effect=[PosePairPending('等待停稳')]*(len(set(ids))-1)+['paired'])
                with patch('autolife_atlas_operations.robot.time.sleep') as sleep:
                    self.assertEqual(interaction_observation(snapshot,transform,lambda:False),(frames[-1],'paired'))
                self.assertEqual(transform.call_count,len(set(ids)))
                self.assertEqual(sleep.call_count,len(ids)-1)

    def test_rejects_persistent_motion_camera_fault_and_cancellation(self):
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.robot import interaction_observation,PosePairPending
        snapshot=Mock(return_value=dict(frame_id=1))
        with patch('autolife_atlas_operations.robot.time.monotonic',side_effect=[0,0,2]),patch('autolife_atlas_operations.robot.time.sleep'):
            with self.assertRaisesRegex(PosePairPending,'仍在运动'):
                interaction_observation(snapshot,Mock(side_effect=PosePairPending('仍在运动')),lambda:False)
        with self.assertRaisesRegex(ValueError,'交互已取消'):
            interaction_observation(snapshot,Mock(),lambda:True)
        with self.assertRaisesRegex(ValueError,'通信离线'):
            interaction_observation(snapshot,Mock(side_effect=ValueError('通信离线')),lambda:False)


class ContainmentReviewTest(unittest.TestCase):
    def test_review_decides_by_relation_for_any_grip(self):
        import json
        from unittest.mock import patch
        from autolife_atlas_operations.interaction import basket_transfer as bt
        for relation,box,expected in [('完全在内',[10,10,90,200],'verify_geometry'),('完全在内',[10,10,90,90],'achieved'),
                                      ('完全在内',[150,150,250,250],'verify_geometry'),('无法判断',[10,10,90,90],'unknown'),
                                      ('完全在外',[150,150,250,250],'correctable'),('部分在内部分在外',[10,10,90,200],'correctable')]:
            reply={'物品框':box,'容器框':[0,0,100,100],'结论':relation,'依据':'可见轮廓'}
            for grip in ('pinch','body'):
                goal=dict(grip=grip,endpoint='',item='测试物品',container='容器')
                with self.subTest(grip=grip,relation=relation),patch.object(bt,'ask',return_value=(json.dumps(reply),'stop')):
                    detail={}
                    self.assertEqual(bt.assess_containment(goal,b'',detail),expected)
                    self.assertEqual(detail['relation'],relation)


    def test_fresh_recheck_resolves_conflict_without_reusing_a_stale_frame(self):
        import cv2,json,time
        from unittest.mock import Mock,patch
        from autolife_atlas_operations.interaction import result_review as rr,basket_transfer as bt
        image=np.full((240,320,3),80,np.uint8)
        jpeg=cv2.imencode('.jpg',image)[1].tobytes()
        goal=dict(item='物品',relation='inside',container='接收容器',endpoint='http://127.0.0.1:1234',
                  receiver_box=[.142,.345,.406,.696],reference_photo=bt.reference_photo(image[106:121,79:88]))
        first=dict(物品框=[246,444,274,504],容器框=[142,294,444,594],结论='完全在外')
        for match,location,expected in [('是','容器内部','achieved'),('否','容器内部','unknown'),
                                        ('是','容器外部','unknown'),('不确定','看不清','unknown')]:
            review=rr.ResultReview('t',goal)
            ids=iter([83547,83547,83548])
            def decode(_):return jpeg,dict(frame_id=next(ids),received=time.monotonic())
            replies=[(json.dumps(first),'stop'),(json.dumps(dict(与特写相同=match,承托位置=location)),'stop')]
            with self.subTest(match=match,location=location),patch.object(rr,'decode_packet',decode),patch.object(bt,'ask',side_effect=replies) as ask:
                review.observe(Mock())
                self.assertEqual(review.result.result(3),expected)
                review.observe(Mock())
                self.assertEqual(ask.call_count,2)
                self.assertNotEqual(ask.call_args.args[2],jpeg)
                self.assertEqual(review.details['first_observation']['frame_id'],83547)
                self.assertEqual(review.details['frame_id'],83548)
                self.assertNotIn('reference_photo',json.dumps(review.details))

    def test_fast_receipt_unreadable_and_stale_frames(self):
        from unittest.mock import Mock,patch
        import time
        from autolife_atlas_operations.interaction import result_review as rr
        for ids,verdicts,expected in [([1],['achieved'],'achieved'),([1],['correctable'],'correctable'),
                                       ([1,2],['unknown','achieved'],'achieved'),
                                       ([1,2],[ValueError('坏回复'),'correctable'],'correctable'),
                                       ([1,1],['unknown'],'unknown')]:
            frames=iter(ids)
            def decode(_):return b'jpeg',dict(frame_id=next(frames,ids[-1]),received=time.monotonic())
            review=rr.ResultReview('t',dict(relation='on'))
            with self.subTest(ids=ids,expected=expected),patch.object(rr,'decode_packet',decode),patch.object(rr,'assess',side_effect=verdicts) as assess:
                review.observe(Mock())
                self.assertEqual(review.result.result(3),expected)
                self.assertEqual(assess.call_count,len(verdicts))
                self.assertEqual(review.rechecking,len(ids)>1)
