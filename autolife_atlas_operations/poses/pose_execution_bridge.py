"""姿态执行与全身复位共用的原厂动作输出适配；不创建Qt窗口。"""
import json,time

def make_bridge(base,context):
    class ReceiptBridge(base):
        outcome = None
        teaching_segments = None
        def __init__(inner):
            super().__init__()
            from rclpy.parameter import Parameter
            inner.set_parameters([Parameter('command_update_rate_hz',value=50.)])
            for timer in inner.timers:
                if timer.callback==inner._advance_motion:
                    timer.timer_period_ns=20_000_000;timer.reset()

        def _publish_vendor(inner,publisher,payload):
            job=getattr(context,'job',None)
            if publisher is getattr(inner,'_gripper_pub',None) and job and job.get('payload_watch'):
                job['payload_watch'].before_output(payload)
            return super()._publish_vendor(publisher,payload)

        def _advance_action(inner):
            from .teaching_replay import advance
            if advance(inner):return
            from .pose_synchronized_output import before_tick
            try:
                before_tick(inner)
                super()._advance_action()
            except (ValueError,KeyError,TypeError) as exc:
                inner._lock('姿态同步计算失败，已停止目标输出：'+str(exc))
                return
            state=inner._action_state
            if state and state['stage']=='hold' and state['record']['keyframes'][state['frame_index']]['hold_sec']==0:
                inner._advance_action_frame(time.monotonic())

        def _publish_action_targets(inner,state,desired,frame):
            if inner.teaching_segments and state['stage']=='transition':
                from .teaching_trajectory import evaluate
                segment=inner.teaching_segments[state['frame_index']]
                desired=evaluate(segment,state['progress'])
                inner._preview.update(desired)
                if segment.get('recorded_timing'):
                    from .teaching_output import publish
                    publish(inner,state,desired)
                    return
                if 'curve' in segment:
                    # Recorded paths can reverse inside a block. Keep
                    # the vendor feedback-lead guard, using each new
                    # curve sample as the local target rather than
                    # clamping the whole curve to its final endpoint.
                    proxy=dict(state);proxy['start_values']=dict(state['commanded_values'])
                    local_frame=dict(frame,joints_deg=desired)
                    from .pose_gripper_intent import publish_pose
                    publish_pose(inner,super()._publish_action_targets,proxy,desired,local_frame)
                    return
                from .pose_synchronized_output import progress,publish_body
                desired=progress(inner,state,segment,state['progress'])
                inner._preview.update(desired)
                from .pose_gripper_intent import publish_pose
                publish_pose(inner,lambda st,q,f:publish_body(inner,st,q,f),state,desired,frame)
                return
            from .pose_gripper_intent import publish_pose
            publish_pose(inner,super()._publish_action_targets,state,desired,frame)

        def _through_point(inner):
            state=inner._action_state
            if not state or not inner.teaching_segments:return False
            i=state['frame_index'];frames=state['record']['keyframes']
            if 'continuous_boundary' in inner.teaching_segments[i]:
                return i<len(frames)-1 and frames[i]['hold_sec']==0 and inner.teaching_segments[i]['continuous_boundary']
            return i<len(frames)-1 and frames[i]['hold_sec']==0 and any(
                abs(v)>1e-8 for v in inner.teaching_segments[i]['v1'].values())

        def _advance_hardware_prepare(inner):
            from .teaching_enable import wait_for_enable_feedback
            if wait_for_enable_feedback(inner):return
            super()._advance_hardware_prepare()
        def _advance_motion(inner):
            if getattr(inner,'task_pause',None) and inner.task_pause.tick():return
            super()._advance_motion()
        def _record_action_event(inner,kind,reason=''):
            # Editor playback and task-flow playback share this bridge.
            # Persist evidence before cancellation clears action state.
            state=inner._action_state
            if not state:
                prepare=getattr(inner,'_hardware_prepare',None)
                if not prepare:return
                try:
                    from control_center_joint_control.joint_definitions import BODY_JOINTS
                    from .core import atomic_json
                    entry=dict(time=time.time(),event=kind,reason=str(reason),name='使能准备',
                        frame_index=0,loop_index=0,stage=prepare.get('stage'),
                        targets=prepare.get('hold_targets',{}),measured=dict(inner._current),
                        commanded={},details=dict(inner._details),
                        lost_joints=inner._communication_lost_joints(BODY_JOINTS),
                        feedback_age_sec=time.monotonic()-inner._feedback_monotonic)
                    with (context.owner.run/'action_events.jsonl').open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
                    if kind in ('stopped','locked'):atomic_json(context.owner.run/'last_action_error.json',entry)
                except (OSError,ValueError,KeyError,TypeError,AttributeError):pass
                return
            try:
                frame=state['record']['keyframes'][state['frame_index']]
                entry=dict(time=time.time(),event=kind,reason=str(reason),name=state['name'],
                    frame_index=state['frame_index']+1,loop_index=state['loop_index'],
                    targets=state.get('replay_desired',frame['joints_deg']),measured=dict(inner._current),
                    segment_end_targets=frame['joints_deg'],recorded_elapsed=state.get('recorded_elapsed'),
                    commanded=dict(state['commanded_values']),details=dict(inner._details),
                    start_values=dict(state['start_values']),progress=state.get('progress'),
                    opening_arrival=state.get('opening_arrival'),
                    feedback_age_sec=time.monotonic()-inner._feedback_monotonic)
                from .core import atomic_json
                with (context.owner.run/'action_events.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
                if kind in ('stopped','locked'):atomic_json(context.owner.run/'last_action_error.json',entry)
            except (OSError,ValueError,KeyError,TypeError,AttributeError):pass
        def _action_target_reached(inner,targets):
            state=inner._action_state
            if not state:return False
            from .pose_jaw_timing import issued
            segment=inner.teaching_segments[state['frame_index']] if inner.teaching_segments else {}
            if not issued(inner,state,segment,targets,wait_after_jaw=False):return False
            # Retries and holds belong to the command stream. Encoder quantization
            # cannot turn a fully published final sample into a failed keyframe.
            return all(abs(state['commanded_values'][n]-v)<=.05 for n,v in targets.items())

        def _action_error_summary(inner,frame):
            errors=sorted(((abs(float(inner._current[n])-float(v)),n,float(v))
                for n,v in frame['joints_deg'].items()),reverse=True)[:3]
            from control_center_joint_control.joint_definitions import GRIPPER_JOINTS
            return '；'.join(f'{n} 实测{inner._current[n]:.3f}/目标{v:.3f}/偏差{e:.3f}'
                            + ('编码单位' if n in GRIPPER_JOINTS else '°') for e,n,v in errors)
        def _advance_action_frame(inner, now):
            state=inner._action_state;index=state['frame_index'];frames=state['record']['keyframes']
            through=inner._through_point()
            old_end=state['frame_started']+frames[index]['transition_sec']
            old_commands=dict(state['commanded_values'])
            from control_center_joint_control.joint_definitions import GRIPPER_JOINTS
            if 'grippers' in state['record']['groups']:
                context.gripper_targets={n:state['commanded_values'][n] for n in GRIPPER_JOINTS}
            inner._record_action_event('frame_completed')
            name = inner._action_state['name']
            deviations=len(inner._action_state.get('arrival_deviations',[]))
            super()._advance_action_frame(now)
            if through and inner._action_state:
                next_state=inner._action_state
                # Preserve the planned tangent and time across a pass
                # point, rather than restarting a rest-to-rest move.
                next_state['start_values']=dict(frames[index]['joints_deg'])
                next_state['commanded_values']=old_commands
                if 'synchronized_clock' in state and not inner.teaching_segments[index].get('recorded_timing') and 'curve' not in inner.teaching_segments[index]:
                    # 普通姿态按反馈共同推进，不能拿原墙钟强行追赶。
                    # 显式交接时钟，下一周期直接沿下一曲线前进，不再多停一周期。
                    next_state['synchronized_clock']=dict(key=(next_state['loop_index'],next_state['frame_index']),progress=0.,last=now)
                    next_state['frame_started']=now
                    return
                if now-old_end<.08:next_state['frame_started']=old_end
                else:
                    inner._cancel_action('通过点跟随滞后，已停止；请降低动作速度后重试')
                    return
            if inner._action_state is None:
                inner.outcome = (name, True, f'动作完成（{deviations}帧以验证后的小偏差衔接）' if deviations else '动作完成')
        def _cancel_action(inner, reason):
            state=inner._action_state
            if state and state.get('stage')=='transition' and state.get('progress',0.)>=1.:
                phases=getattr(context,'teaching_phases',[]);index=state['frame_index']
                phase=phases[index][1] if index<len(phases) else '姿态到位检查'
                frame=state['record']['keyframes'][index]
                reason=f'{phase}：{reason}；'+inner._action_error_summary(frame)
            inner._record_action_event('stopped',reason)
            if inner._action_state: inner.outcome = (inner._action_state['name'], False, reason)
            super()._cancel_action(reason)
        def _lock(inner, reason):
            if '通信离线' in str(reason):
                from control_center_joint_control.joint_definitions import ALL_JOINTS
                lost=inner._communication_lost_joints(ALL_JOINTS)
                if lost:reason=str(reason)+'：'+'、'.join(lost)
            inner.last_lock_reason=str(reason)
            inner._record_action_event('locked',reason)
            if inner._action_state: inner.outcome = (inner._action_state['name'], False, reason)
            super()._lock(reason)
    return ReceiptBridge
