"""ROS navigation client in its own process. Never publishes chassis velocity."""
from .runtime_identity import identity
from .navigation_ab import ISOLATE_TASK_NAVIGATION as AB_NAVIGATION
import argparse,json,math,queue,sys,threading,time
from pathlib import Path
import numpy as np
from .navigation_state import guard_message,may_rearm,LatestImages
from .navigation_logic import (active_map,map_catalog,write_active,startup_map,local_map_settings,waypoint_poses,parking_chains,
                               GoalProgress,LocalizationGate,NavigationPause,StationaryHistory,IDLE)


_emit_lock=threading.Lock()
_event_file=None
def emit(event,**data):
    with _emit_lock:
        record=dict(event=event,**data)
        if _event_file is not None and event!='nav_snapshot':
            try:
                with _event_file.open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(time=time.time(),**record),ensure_ascii=False)+'\n')
            except OSError:pass
        print(json.dumps(record,ensure_ascii=False),flush=True)


def navigation_request(command,chains=None):
    from control_center_navigation.srv import NavigateToWaypoint,NavigateToPoseRefined
    pose=command.get('return_pose')
    dock=command.get('return_dock')
    if dock:
        pose=None
    if dock and command.get('workflow') is True:
        from .operation_docking import chain_api
        chain=(chains or {}).get(command['name'])
        if chain and chain_api().chain_fingerprint(chain)==dock.get('fingerprint'):
            samples=chain_api().sample_chain(chain)
            index=dock.get('index')
            if type(index) is int and 0<=index<len(samples):
                pose=[samples[index][k] for k in ('x','y','yaw')]
    if pose is None:
        req=NavigateToWaypoint.Request()
        req.name=command['name']
        return 'navigate',req,req.name
    from .table_visits import POSE_GOAL,valid_pose
    if command.get('workflow') is not True or (command['name']!=POSE_GOAL and not dock) or not valid_pose(pose):
        raise ValueError('本轮桌前坐标无效')
    req=NavigateToPoseRefined.Request()
    req.x,req.y,req.yaw=map(float,pose)
    req.frame_id='map'
    # The waypoint manager publishes this public label for transient coordinates.
    return 'return_pose',req,'地图指定位置'


def transport_reference(command,run,operation,arm):
    """Only a manipulation handoff has a transport posture to supervise."""
    if operation is not None:
        if arm is None:
            raise ValueError('未收到当前运输姿态')
        measured=arm[1]
        if any(abs(v-operation['source_q'][n])>3. for n,v in measured.items() if 'Gripper' not in n):
            raise ValueError('预览后身体或手臂姿态改变，请重新识别')
        return dict(measured)
    if command.get('workflow') is True:
        from .task_flow import validate_navigation_step
        validate_navigation_step(command,json.loads((run/'task_flow.json').read_text('utf8')))
        return None
    path='prepare_result.json' if command['leg']=='to_shelf' else 'demo_grasp_result.json'
    record=json.loads((run/path).read_text('utf8'))
    if record.get('status') not in ('prepared','completed') or not isinstance(record.get('q'),dict):
        raise ValueError('前一机械臂阶段未完成')
    return record['q']


def check_transport(expected,arm,now):
    if expected is None:
        return
    if arm is None or now-arm[0]>.5:
        raise ValueError('关节反馈过期，停止运输导航')
    for joint,value in arm[1].items():
        tolerance=8. if joint in ('Joint_Left_Gripper','Joint_Right_Gripper') else 3.
        if joint not in expected or abs(value-expected[joint])>tolerance:
            raise ValueError('手臂或身体已偏离运输姿态，停止导航')


def cleanup_reobserve_notice(goal,status):
    return bool(goal.get('operation_token') and status.get('cleanup_reobserve')==goal['operation_token']
                and status.get('state')=='failed' and status.get('active_waypoint')==goal['name']
                and float(status.get('stamp',0))>goal['progress'].sent_stamp)


def main():
    global _event_file
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    run=Path(args.run)
    _event_file=run/'navigation_events.jsonl'
    import cv2,rclpy,tf2_ros
    from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
    from nav_msgs.msg import OccupancyGrid,Odometry
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from std_msgs.msg import String,Bool
    from std_srvs.srv import Trigger,Empty
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.srv import LoadMap
    from nav2_msgs.msg import Costmap
    from control_center_navigation.srv import ListWaypoints,NavigateToWaypoint,NavigateToPoseRefined,SwitchWaypointMap
    rclpy.init();node=rclpy.create_node('grasp306_navigation_client')
    from .navigation_runtime import NavigationRuntime
    runtime=NavigationRuntime(run,emit,lambda:[i.node_name for i in node.get_publishers_info_by_topic('/map')])
    tf=tf2_ros.Buffer();listener=tf2_ros.TransformListener(tf,node)
    commands=queue.Queue();running=True
    def reader():
        for line in sys.stdin:
            try:commands.put(json.loads(line))
            except ValueError:pass
        commands.put({'action':'quit'})
    threading.Thread(target=reader,daemon=True).start()
    clients={key:node.create_client(kind,topic) for key,kind,topic in [
        ('return_pose',NavigateToPoseRefined,'/navigate_to_pose_refined'),('list',ListWaypoints,'/list_waypoints'),('navigate',NavigateToWaypoint,'/navigate_to_waypoint'),
        ('pause',Trigger,'/pause_navigation'),('resume',Trigger,'/resume_navigation'),
        ('stop_ready',Trigger,'/navigation_stop_ready'),
        ('rearm',Trigger,'/control_center/rearm_vr_navigation'),
        ('nomotion',Empty,'/request_nomotion_update'),
        ('cancel',Trigger,'/cancel_navigation'),('load',LoadMap,'/map_server/load_map'),
        ('switch',SwitchWaypointMap,'/switch_waypoint_map'),
        ('relocalize',Trigger,'/cartographer_global_relocalization/relocalize'),
        ('cancel_localization',Trigger,'/cartographer_global_relocalization/cancel')]}
    latest={};odom=None;odom_stamp=None;nav_bool=False;actions={};names=[];map_meta=None;arm=None
    localization_status={};obstacle_meta=None;obstacle_time=0.
    operation_grid=None;operation_grid_time=0.;operation_screen_token=None
    nav2_readiness={};nav2_readiness_time=0.
    guard={};guard_time=0.;rearm_future=None;rearm_sent=0.;rearm_automatic=False
    images=LatestImages();last_obstacle_submit=0.
    goal=None;ack=False;arrived=False;cancel_reason=None;cancel_sent=False
    stationary=StationaryHistory()
    if AB_NAVIGATION:emit('nav_message',text='导航对照：保留姿态准备，隔离重复姿态一致性/停稳等待；基础停车与定位保护保留')
    pause=NavigationPause();last_pause_tick=time.monotonic()
    sent_at=0.;last_publish=0.;last_list=0.;list_future=None;map_op=None;map_fault=False
    pending=None;pending_kind=None;pending_time=0.;stopping=False;cancel_time=0.
    manual_pending=None
    localization_gate=LocalizationGate();pose_reason='等待定位坐标'
    scan_future=None
    last_scan_request=-math.inf
    def readiness(m):
        nonlocal nav2_readiness,nav2_readiness_time
        try:
            value=json.loads(m.data)
            if not isinstance(value,dict) or type(value.get('ready')) is not bool:return
            nav2_readiness=value;nav2_readiness_time=time.monotonic()
        except (ValueError,TypeError):pass
    def guard_status(m):
        nonlocal guard,guard_time
        try:
            value=json.loads(m.data)
            if type(value.get("navigation_allowed")) is not bool:return
            guard=value;guard_time=time.monotonic()
        except (ValueError,TypeError,AttributeError):pass
    def guard_reason():
        return guard_message(guard,time.monotonic()-guard_time)
    def navigation_ready():
        return (clients['navigate'].service_is_ready() and time.monotonic()-nav2_readiness_time<3.
                and nav2_readiness.get('ready') is True)
    def status(m):
        nonlocal latest,arrived,cancel_reason
        try:
            data=json.loads(m.data);latest=data
            localization_gate.navigation(data)
            if goal and not cancel_reason:
                if cleanup_reobserve_notice(goal,data):
                    goal['reobserve']=data['message']
                    goal['progress'].seen=True
                    return
                if (data.get('state')=='paused' and goal.get('workflow') and
                    pause.owns_paused_status((run/'task_pause').exists(),float(data.get('stamp',0)))):return
                if (goal.get('used_return_dock') and goal['progress'].seen and data.get('state')=='failed'
                        and data.get('result_status')==6 and data.get('active_waypoint')==goal['progress'].name
                        and float(data.get('stamp',0))>goal['progress'].sent_stamp):
                    goal['return_route_failed']=True
                result=goal['progress'].update(data)
                if result=='arrived':arrived=True
        except ValueError as exc:
            if goal:cancel_reason=str(exc)
    def odometry(m):
        nonlocal odom,odom_stamp
        stamp=(m.header.stamp.sec,m.header.stamp.nanosec)
        if stamp==odom_stamp:return
        odom_stamp=stamp;v=m.twist.twist
        odom=(time.monotonic(),math.hypot(v.linear.x,v.linear.y),abs(v.angular.z))
        stationary.add(*odom)
    def vendor(m):
        nonlocal nav_bool
        nav_bool=m.data
    def localization(m):
        nonlocal localization_status
        try:
            localization_status=json.loads(m.data)
            # Attempt counts reset on every retry. Success is confirmed using
            # this request's initialpose + AMCL + fresh TF, never counter ordering.
        except (ValueError,TypeError):pass
    def initial_pose(m):
        if m.header.frame_id=='map':
            p=m.pose.pose.position;q=m.pose.pose.orientation
            localization_gate.initial(m.header.stamp.sec+m.header.stamp.nanosec/1e9,
                [p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
    def amcl_pose(m):
        if m.header.frame_id!='map':return
        p=m.pose.pose.position;q=m.pose.pose.orientation;c=m.pose.covariance
        localization_gate.amcl(m.header.stamp.sec+m.header.stamp.nanosec/1e9,
            [p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))],[c[0],c[7],c[35]])
    def joints(m):
        nonlocal arm
        from autolife_handeye_calibration_306.core import BODY,NECK,ARMS
        try:
            d=json.loads(m.data);q={}
            for key,ns in [('leg_waist_joint_state',BODY),('neck_joint_state',NECK),
                           ('left_arm_joint_state',ARMS['left']),('right_arm_joint_state',ARMS['right']),
                           ('left_gripper_state',['Joint_Left_Gripper']),('right_gripper_state',['Joint_Right_Gripper'])]:
                if any(d[key].get('communication_lost',[])) or len(d[key]['position'])!=len(ns):return
                q.update(zip(ns,d[key]['position']))
            if all(math.isfinite(v) for v in q.values()):
                arm=(time.monotonic(),q)
        except (ValueError,KeyError,TypeError):pass
    def render_map(m):
        nonlocal map_meta
        try:
            w,h=m.info.width,m.info.height
            grid=np.asarray(m.data,dtype=np.int16).reshape(h,w)
            pixels=np.full((h,w),38,dtype=np.uint8);pixels[grid==0]=230;pixels[grid>0]=0
            pixels=np.flipud(pixels);scale=min(1.,1600/w,1600/h)
            pixels=cv2.resize(pixels,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_NEAREST)
            temp=run/'map_next.png';cv2.imwrite(str(temp),pixels);temp.replace(run/'navigation_map.png')
            p=m.info.origin.position;q=m.info.origin.orientation
            map_meta=dict(width=w,height=h,resolution=m.info.resolution,x=p.x,y=p.y,
                          yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
        except (ValueError,ZeroDivisionError):pass
    def render_obstacle(m):
        nonlocal obstacle_meta,obstacle_time
        if m.header.frame_id!='map' or time.monotonic()-obstacle_time<.5:return
        info=m.metadata;w,h=info.size_x,info.size_y
        if not w or not h:return
        a=np.asarray(m.data,dtype=np.uint8).reshape(h,w)
        pixels=np.zeros((h,w,4),np.uint8);pixels[a==254]=[65,65,245,200]
        pixels=np.flipud(pixels);scale=min(1.,1600/w,1600/h)
        pixels=cv2.resize(pixels,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_NEAREST)
        temp=run/'obstacles_next.png';cv2.imwrite(str(temp),pixels);temp.replace(run/'navigation_obstacles.png')
        p=info.origin.position;q=info.origin.orientation
        obstacle_meta=dict(width=w,height=h,resolution=info.resolution,x=p.x,y=p.y,
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
        obstacle_time=time.monotonic()
    def map_received(m):
        images.submit('map',render_map,m)
    def obstacle_received(m):
        nonlocal last_obstacle_submit,operation_grid,operation_grid_time
        operation_grid=m;operation_grid_time=time.monotonic()
        if time.monotonic()-last_obstacle_submit<.5:return
        last_obstacle_submit=time.monotonic()
        images.submit('obstacles',render_obstacle,m)
    qos=QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    # A short-lived voice-only preference; expiry restores control-center behavior.
    proximity_publisher=node.create_publisher(Bool,'/grasp306/proximity_voice_enabled',1)
    last_voice_publish=-1e9
    from .voice_settings import read_proximity_voice
    chain_publisher=node.create_publisher(String,'/navigation/parking_chain_command',10)
    initial_publisher=node.create_publisher(PoseWithCovarianceStamped,'/initialpose',qos)
    node.create_subscription(String,'/waypoints/navigation_status',status,qos)
    node.create_subscription(String,'/navigation/readiness',readiness,qos)
    node.create_subscription(String,'/control_center/motion_guard_status',guard_status,qos)
    node.create_subscription(String,'/global_relocalization/status',localization,qos)
    node.create_subscription(PoseWithCovarianceStamped,'/initialpose',initial_pose,qos)
    node.create_subscription(PoseWithCovarianceStamped,'/amcl_pose',amcl_pose,qos)
    node.create_subscription(OccupancyGrid,'/map',map_received,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Costmap,'/global_costmap/costmap_raw',obstacle_received,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Odometry,f'/topic_gv_wheel_odom_{identity().topic_suffix}',odometry,qos_profile_sensor_data)
    node.create_subscription(Bool,f'/robot_navigation_{identity().topic_suffix}/is_navigating',vendor,10)
    node.create_subscription(String,f'/topic_arm_whole_body_and_gripper_current_joints_status_{identity().topic_suffix}',joints,qos_profile_sensor_data)
    for topic in ('/navigate_to_pose/_action/status','/navigate_through_poses/_action/status','/dock_robot/_action/status'):
        node.create_subscription(GoalStatusArray,topic,lambda m,k=topic:actions.update({k:any(s.status in (1,2,3) for s in m.status_list)}),qos)
    def call(kind,request):
        if not clients[kind].service_is_ready():raise ValueError('请点击“启动导航”，等待后台就绪（'+kind+'服务未就绪）')
        return clients[kind].call_async(request)
    def busy():return nav_bool or any(actions.values()) or latest.get('state','idle') not in IDLE or latest.get('state')=='paused'
    def still():return odom is not None and time.monotonic()-odom[0]<.4 and odom[1]<.015 and odom[2]<.025
    def pose():
        nonlocal pose_reason
        try:
            t=tf.lookup_transform('map','base_link',rclpy.time.Time())
            now_stamp=node.get_clock().now().nanoseconds/1e9
            if now_stamp-t.header.stamp.sec-t.header.stamp.nanosec/1e9>1.:
                pose_reason='定位坐标TF已过期';return None
            p=t.transform.translation;q=t.transform.rotation
            current=[p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))]
            if not all(math.isfinite(v) for v in current):pose_reason='定位坐标无效';return None
            if (localization_gate.pending and localization_gate.initial_stamp and
                    t.header.stamp.sec+t.header.stamp.nanosec/1e9<localization_gate.initial_stamp):
                pose_reason='等待此次定位的坐标变换';return None
            if not localization_gate.check(current,now_stamp):
                pose_reason='等待本轮定位确认（支持控制中心手动定位）';return None
            pose_reason='';return current
        except Exception as exc:pose_reason='未收到map到base_link坐标变换：'+str(exc)[:100];return None
    try:
        while running and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.025);now=time.monotonic()
            (run/'navigation_bridge_heartbeat').touch()
            # 抓放规划只查询候选格子是否空闲，不下发运动；每个请求最多六点。
            screen=run/'operation_screen_request.json'
            if screen.exists():
                from .core import atomic_json
                query=json.loads(screen.read_text('utf8'))
                if query.get('token')!=operation_screen_token:
                    operation_screen_token=query.get('token');reply={'token':operation_screen_token}
                    try:
                        from .operation_docking import chain_api
                        import yaml
                        from .navigation_logic import NAV
                        if query['map']!=active_map() or not 0<=now-query['created']<2.:raise ValueError('操作停靠预筛地图或请求已改变')
                        if operation_grid is None or now-operation_grid_time>3. or operation_grid.header.frame_id!='map':
                            raise ValueError('操作停靠预筛缺少最新全局代价地图')
                        candidates=query['candidates']
                        if len(candidates)>6:raise ValueError('操作候选数量无效')
                        config=yaml.safe_load((NAV/'config/nav2_params.yaml').read_text())
                        polygon=yaml.safe_load(config['local_costmap']['local_costmap']['ros__parameters']['footprint'])
                        footprint=(min(v[0] for v in polygon),max(v[0] for v in polygon),min(v[1] for v in polygon),max(v[1] for v in polygon))
                        api=chain_api();m=operation_grid.metadata;q=m.origin.orientation
                        origin=(m.origin.position.x,m.origin.position.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
                        reply['allowed']=[];reply['rejected']=[]
                        for c in candidates:
                            clear=api.rectangle_clear(operation_grid.data,m.size_x,m.size_y,m.resolution,
                                origin,[c[k] for k in ('x','y','yaw')],footprint,float(query['clearance']),lethal=254)
                            if clear is True:reply['allowed'].append(c['index'])
                            else:reply['rejected'].append(dict(index=c['index'],reason='occupied' if clear is False else 'unknown_or_outside_map'))
                    except Exception as exc:reply['error']=str(exc)
                    atomic_json(run/'operation_screen_result.json',reply)
            if not (run/'heartbeat').exists() or time.time()-(run/'heartbeat').stat().st_mtime>4.:
                stopping=True
                if goal:cancel_reason='抓取界面心跳中断，已请求取消本次导航'
            if goal and (run/'stop').exists():cancel_reason=cancel_reason or '用户停止演示'
            if not stopping and now-last_voice_publish>=.5:
                proximity_publisher.publish(Bool(data=read_proximity_voice(run/'voice_settings.json')))
                last_voice_publish=now
            if rearm_future is not None and (rearm_future.done() or now-rearm_sent>3.):
                try:
                    if not rearm_future.done():raise ValueError('导航恢复确认超时，请稍后重新点击启动导航')
                    response=rearm_future.result()
                    if not response.success:raise ValueError(response.message)
                    emit('nav_message',text=response.message+'；旧目标不会自动继续')
                except Exception as exc:
                    if not rearm_automatic:emit('nav_error',text=str(exc))
                rearm_future=None
            if (not stopping and rearm_future is None and now-rearm_sent>=1. and
                    clients['rearm'].service_is_ready() and
                    may_rearm(guard,now-guard_time,'grasp-nav-'+run.name,
                        not (goal or pending or map_op or busy()),
                        still() and stationary.ready(now))):
                rearm_future=clients['rearm'].call_async(Trigger.Request())
                rearm_sent=now;rearm_automatic=True
            if stopping and not goal and pending is None and not runtime.starting:break
            try:
                cmd=commands.get_nowait()
                action=cmd['action']
                if action in ('stop','quit'):
                    if goal:cancel_reason='用户停止演示'
                    if action=='quit':stopping=True
                elif action=='start_navigation':
                    if goal or pending or map_op or busy() or not still():raise ValueError('请停止任务并等待底盘停稳后启动导航')
                    if clients['navigate'].service_is_ready():
                        if guard_reason():
                            if guard.get('reason_code') not in ('recovery_pending',None):raise ValueError(guard_reason())
                            if rearm_future is not None:raise ValueError('正在确认导航恢复，请稍候')
                            rearm_future=call('rearm',Trigger.Request());rearm_sent=now;rearm_automatic=False
                            emit('nav_message',text='正在确认心跳、旧目标取消和底盘停稳；不自动续跑')
                        else:emit('nav_message',text='已连接现有导航后台，无需重复启动')
                    else:runtime.start(startup_map())
                elif action=='navigate':
                    if guard_reason():raise ValueError(guard_reason())
                    if map_fault:raise ValueError('地图切换尚未完整确认，请重新加载地图后再开始')
                    if goal or pending or map_op or busy():raise ValueError('其他导航或地图操作仍在进行，未接管')
                    if not still() or pose() is None:raise ValueError('底盘尚未停稳或定位未就绪')
                    return_pose=cmd.get('return_pose')
                    if return_pose is not None and (cmd.get('workflow') is not True or cmd.get('operation_token')):raise ValueError('桌前返程请求无效')
                    if cmd['map']!=active_map() or (return_pose is None and cmd['name'] not in names):raise ValueError('地图或航点已改变，请重新选择')
                    ab_navigation=AB_NAVIGATION and cmd.get('workflow') is True and not cmd.get('operation_token')
                    operation=None
                    if cmd.get('operation_token'):
                        from .operation_docking import validate,chain_api
                        operation=json.loads((run/'mobile_reach_request.json').read_text('utf8'))
                        validate(operation,cmd['operation_token'])
                        if operation['map']!=cmd['map'] or operation['chain_name']!=cmd['name']:raise ValueError('操作停靠关联已改变')
                        control=json.loads((run/'mobile_reach_control.json').read_text('utf8'))
                        if control.get('operation')=='idle_navigation':
                            from .held_receipt import has_held
                            if control.get('token')!=cmd['operation_token'] or operation['kind']!='grasp' or has_held(run):
                                raise ValueError('空载停靠交接已改变')
                        else:
                            state=json.loads((run/'parallel_prepare_state.json').read_text('utf8'))
                            if control.get('operation')!='release_base' or state.get('status')!='base_released' or state.get('token')!=control.get('prepare_token') or now-state.get('stamp',0)>.5:
                                raise ValueError('操作停靠尚未取得底盘控制交接')
                        current=pose()
                        if current is None or math.dist(current[:2],operation['source_map_pose'][:2])>.05:
                            raise ValueError('预览后底盘位置改变，请重新识别')
                        delta=current[2]-operation['source_map_pose'][2]
                        if abs(math.atan2(math.sin(delta),math.cos(delta)))>.05:raise ValueError('预览后底盘朝向改变，请重新识别')
                        if node.count_subscribers('/navigation/parking_chain_command')<1:raise ValueError('停靠链后台未就绪')
                    expected=transport_reference(cmd,run,operation,arm)
                    check_transport(expected,arm,now)
                    if not navigation_ready():raise ValueError(nav2_readiness.get('reason','导航正在初始化，请等待定位与控制器激活'))
                    service,req,status_name=navigation_request(cmd,parking_chains(cmd['map']) if cmd.get('return_dock') else None)
                    goal={**cmd,'used_return_dock':bool(cmd.get('return_dock') and service=='return_pose'),'ab_navigation':ab_navigation,'expected_q':expected,'progress':GoalProgress(status_name,node.get_clock().now().nanoseconds/1e9)}
                    ack=False;arrived=False;stationary.reset();cancel_reason=None;cancel_sent=False;sent_at=now
                    if operation:
                        chain_publisher.publish(String(data=json.dumps(dict(action='navigate_operation',map_key=cmd['map'],name=cmd['name'],
                            operation={'chain_sha256':operation['chain_sha256'],'candidates':operation['candidates'],
                                       'cleanup_token':cmd['operation_token'] if operation.get('resume',{}).get('cleanup_step') and cmd.get('workflow') and operation.get('kind')=='grasp' else None}),ensure_ascii=False)))
                        ack=True;emit('nav_started',run_id=goal['run_id'],leg=goal['leg'])
                    else:
                        try:pending=call(service,req)
                        except Exception:goal=None;raise
                        pending_kind='navigate';pending_time=now
                elif action=='map':
                    if goal or pending or busy() or not still():raise ValueError('请停止导航并停稳后再更换地图')
                    path=str(Path(cmd['path']).resolve())
                    if path not in [m['path'] for m in map_catalog()]:raise ValueError('地图不在控制中心地图库')
                    if not clients['switch'].service_is_ready():
                        if (runtime.starting or runtime.map_owners() or clients['load'].service_is_ready()
                                or clients['navigate'].service_is_ready() or (runtime.process and runtime.process.poll() is None)):
                            raise ValueError('航点切换服务未就绪')
                        write_active(path,local_map_settings(path)['waypoints_file'])
                        emit('nav_message',text='已选择启动地图：'+Path(path).stem)
                        continue
                    map_op=dict(new=path,old=active_map());req=LoadMap.Request();req.map_url=path
                    localization_gate.request(node.get_clock().now().nanoseconds/1e9)
                    pending=call('load',req);pending_kind='load';pending_time=now
                elif action=='initial_pose':
                    if goal or (pending and pending_kind not in ('relocalize','manual_cancel')) or map_op or busy() or not still():raise ValueError('请停止任务并停稳后手动重定位')
                    if not clients['relocalize'].service_is_ready() or not map_meta:raise ValueError('导航定位后台或地图尚未就绪')
                    if cmd.get('map')!=active_map():raise ValueError('地图已改变，请在新地图上重新选择位置')
                    values=[float(cmd[k]) for k in ('x','y','yaw')]
                    if not all(math.isfinite(v) for v in values):raise ValueError('定位坐标必须是有限数值')
                    from .navigation_map import world_to_pixel
                    px,py=world_to_pixel(map_meta,*values[:2])
                    if not 0<=px<map_meta['width'] or not 0<=py<map_meta['height']:raise ValueError('定位点超出地图范围')
                    if not clients['cancel_localization'].service_is_ready():raise ValueError('定位后台尚未支持手动接管，请关闭并重开导航后台加载新版')
                    if pending is not None and pending_kind=='manual_cancel':
                        manual_pending=(values,cmd['map'])
                        continue
                    manual_pending=(values,cmd['map'])
                    pending=call('cancel_localization',Trigger.Request());pending_kind='manual_cancel';pending_time=now
                elif action=='relocalize':
                    if goal or pending or busy() or not still():raise ValueError('请停止导航并停稳后重定位')
                    if not clients['relocalize'].service_is_ready():raise ValueError('请先启动导航定位后台')
                    localization_gate.request(node.get_clock().now().nanoseconds/1e9)
                    pending=call('relocalize',Trigger.Request());pending_kind='relocalize';pending_time=now
            except queue.Empty:pass
            except Exception as exc:
                if cmd.get('action')=='map' and pending is None:map_op=None
                emit('nav_error',text=str(exc),leg=cmd.get('leg'),run_id=cmd.get('run_id'))
            if pending is not None and pending.done():
                kind=pending_kind;future=pending;pending=None
                try:
                    response=future.result()
                    if kind=='navigate':
                        if not response.success:
                            # 明确拒绝意味着没有启动目标，无需再取消一个不存在的任务。
                            emit('nav_done',success=False,leg=goal['leg'],run_id=goal['run_id'],text=response.message)
                            goal=None
                            raise ValueError(response.message)
                        ack=True
                        emit('nav_started',run_id=goal['run_id'],leg=goal['leg'])
                    elif kind=='load':
                        if response.result!=0:raise ValueError('地图加载失败：'+str(response.result))
                        req=SwitchWaypointMap.Request();req.map_yaml=map_op['new']
                        pending=call('switch',req);pending_kind='switch';pending_time=now
                    elif kind=='switch':
                        if not response.success:raise ValueError(response.message)
                        write_active(map_op['new'],response.waypoints_file);names=list(response.names);map_op=None;map_fault=False
                        pending=call('relocalize',Trigger.Request());pending_kind='relocalize';pending_time=now
                        emit('nav_message',text='地图和航点库已同步，正在重新定位')
                    elif kind=='rollback':
                        if response.result!=0:raise ValueError('恢复原地图失败，请在控制中心检查')
                        req=SwitchWaypointMap.Request();req.map_yaml=map_op['old']
                        pending=call('switch',req);pending_kind='rollback_switch';pending_time=now
                    elif kind=='rollback_switch':
                        if not response.success:raise ValueError('恢复原航点库失败，请在控制中心检查')
                        names=list(response.names);map_op=None;map_fault=False
                        emit('nav_error',text='切换未完成，已恢复原地图和航点库，请重试')
                    elif kind=='cancel':
                        if not response.success:emit('nav_error',text='取消导航未确认：'+response.message)
                    elif kind=='manual_cancel':
                        values,selected_map=manual_pending;manual_pending=None
                        if not response.success:raise ValueError('全局搜索尚未停止，未覆盖定位：'+response.message)
                        if stopping or busy() or not still() or selected_map!=active_map():raise ValueError('手动定位确认期间状态改变，未发布位置，请停稳后重试')
                        m=PoseWithCovarianceStamped();m.header.frame_id='map';m.header.stamp=node.get_clock().now().to_msg()
                        m.pose.pose.position.x=values[0];m.pose.pose.position.y=values[1]
                        m.pose.pose.orientation.z=math.sin(values[2]/2);m.pose.pose.orientation.w=math.cos(values[2]/2)
                        m.pose.covariance[0]=.01;m.pose.covariance[7]=.01;m.pose.covariance[35]=math.radians(10)**2
                        stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9
                        localization_gate.request(stamp,manual=True)
                        last_publish=0.;last_scan_request=-math.inf
                        localization_gate.initial(stamp,values);initial_publisher.publish(m)
                        emit('nav_message',text='手动定位已提交，等待AMCL与坐标变换确认；不会移动机器人')
                    elif kind=='relocalize':
                        if not response.success:raise ValueError(response.message)
                        emit('nav_message',text=response.message)
                except Exception as exc:
                    if goal:cancel_reason=str(exc)
                    if map_op and kind=='switch':
                        map_fault=True
                        req=LoadMap.Request();req.map_url=map_op['old']
                        try:pending=call('load',req);pending_kind='rollback';pending_time=now
                        except Exception:map_op=None
                    elif map_op:
                        map_fault=True;map_op=None
                    emit('nav_error',text=str(exc))
            if pending is not None and now-pending_time>10:
                # Do not forget a navigation request whose response might arrive late.
                if goal:cancel_reason=cancel_reason or '导航请求响应超时，等待取消确认'
                elif now-pending_time>20:
                    if map_op:map_fault=True
                    emit('nav_error',text='导航服务响应超时，请检查控制中心');pending=None;map_op=None
            if goal:
                if goal.get('workflow') and ((run/'task_pause').exists() or pause.confirmed or pause.future):sent_at+=max(0,now-last_pause_tick)
                wanted=goal.get('workflow',False) and (run/'task_pause').exists()
                if ack and not arrived and not cancel_reason and pending is None:
                    try:
                        changed=pause.tick(wanted,now,lambda key:call(key,Trigger.Request()))
                        if changed is not None:
                            if not changed:pause.last_resume_stamp=node.get_clock().now().nanoseconds/1e9
                            emit('nav_pause_state',paused=changed,leg=goal['leg'],run_id=goal['run_id'])
                    except Exception as exc:cancel_reason='导航暂停/继续不可用：'+str(exc)
                try:check_transport(goal['expected_q'],arm,now)
                except ValueError as exc:cancel_reason=cancel_reason or str(exc)
                if goal.get('operation_token') and not goal['progress'].seen and now-sent_at>5.:cancel_reason='停靠链未确认接收本次操作目标'
                if now-sent_at>600:cancel_reason='导航超过10分钟，已停止本轮演示'
                try:
                    if active_map()!=goal['map']:cancel_reason='当前地图改变，演示停止'
                except Exception:cancel_reason='当前地图配置不可读，演示停止'
                if cancel_reason and pending is None and not cancel_sent:
                    # Never cancel a replacement target belonging to another operator.
                    if latest.get('active_waypoint') not in (None,'',goal['progress'].name):
                        emit('nav_done',success=False,leg=goal['leg'],run_id=goal['run_id'],text=cancel_reason);goal=None
                    else:
                        try:
                            pending=call('cancel',Trigger.Request());pending_kind='cancel';pending_time=now
                            cancel_sent=True;cancel_time=now
                        except Exception as exc:emit('nav_error',text=str(exc));time.sleep(.1)
                if goal and cancel_sent and pending is None and still() and not any(actions.values()):
                    retry_site=bool(goal.get('return_route_failed') and not stopping and not wanted
                                    and not (run/'stop').exists() and navigation_ready() and latest.get('active_waypoint') in ('',None,goal['progress'].name))
                    emit('nav_done',success=False,leg=goal['leg'],run_id=goal['run_id'],text=cancel_reason,retry_site=retry_site);goal=None
                elif goal and ack and goal.get('reobserve') and not cancel_reason:
                    if still() and not any(actions.values()) and not nav_bool and not wanted:
                        emit('nav_done',success=False,outcome='reobserve',leg=goal['leg'],run_id=goal['run_id'],text=goal['reobserve'])
                        goal=None
                elif goal and ack and arrived and not cancel_reason:
                    if still() and (goal.get('ab_navigation',False) or stationary.ready(now)):
                        emit('nav_done',success=True,leg=goal['leg'],run_id=goal['run_id'],name=goal['name'],map=goal['map'],used_return_dock=goal['used_return_dock'])
                        goal=None
            if goal is None:pause=NavigationPause()
            last_pause_tick=now
            if not pending and not map_op and now-last_list>2 and clients['list'].service_is_ready() and list_future is None:
                list_future=clients['list'].call_async(ListWaypoints.Request());last_list=now
            if list_future is not None and list_future.done():
                try:
                    response=list_future.result()
                    if response.success:names=list(response.names)
                except Exception:pass
                list_future=None
            fast_localization=localization_gate.pending and bool(localization_gate.initial_stamp)
            if (fast_localization and still() and now-last_scan_request>=.20
                    and (scan_future is None or scan_future.done()) and clients['nomotion'].service_is_ready()):
                scan_future=clients['nomotion'].call_async(Empty.Request());last_scan_request=now
            if now-last_publish>(.10 if fast_localization else .5):
                last_publish=now
                runtime.check_health()
                try:current_map=active_map()
                except Exception:current_map=''
                current_pose=pose()

                snapshot=dict(maps=map_catalog(),active_map=current_map,names=names,
                     library=waypoint_poses(None),waypoints=waypoint_poses(names),parking_chains=parking_chains(current_map) if current_map else {},pose=current_pose,meta=map_meta,
                     ready=current_pose is not None and navigation_ready() and not map_fault and not guard_reason(),guard_reason=guard_reason() if clients['navigate'].service_is_ready() else '',
                     recovering=bool(guard.get('reason_code')=='recovery_pending'),readiness_reason=nav2_readiness.get('reason','等待导航后台'),busy=bool(goal or pending or map_op or busy()),
                     manual_ready=not (goal or map_op or busy() or (pending and pending_kind not in ('relocalize','manual_cancel'))) and bool(map_meta) and clients['cancel_localization'].service_is_ready(),
                     localization_ready=clients['relocalize'].service_is_ready(),localization=localization_status,
                     startup_error=runtime.error,
                     starting=runtime.starting or bool(runtime.started and not runtime.error and not navigation_ready() and not guard_reason() and now-runtime.started<90.),
                     obstacle_meta=obstacle_meta if now-obstacle_time<3 else None,
                     service_ready=clients['navigate'].service_is_ready(),map_fault=map_fault,
                     pose_reason=pose_reason,localization_pending=localization_gate.pending,
                     pending_pose=localization_gate.requested_pose if localization_gate.pending else None,
                     snapshot_time=time.time(),navigation=latest)
                emit('nav_snapshot',**snapshot)
                from .core import atomic_json
                atomic_json(run/'navigation_state.json',snapshot)
    finally:
        images.close()
        if goal and latest.get('active_waypoint') in (None,'',goal['progress'].name) and clients['cancel'].service_is_ready():
            try:
                future=clients['cancel'].call_async(Trigger.Request())
                deadline=time.monotonic()+3
                while not future.done() and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.05)
            except Exception:pass
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
