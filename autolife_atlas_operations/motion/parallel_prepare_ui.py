"""仅任务执行入口创建准备进程；确认规划后接管为原 motion 进程。"""
import sys
import json
import uuid
from PyQt5 import QtCore as C
from .core import atomic_json


class ParallelPrepare(C.QObject):
    def __init__(self,owner,kind,side=None,token=None):
        super().__init__(owner);self.owner=owner;self.kind=kind;self.side=side;self.token=token or uuid.uuid4().hex;self.handed=False;self._finished=False
        workflow = getattr(owner, 'workflow', None)
        self.workflow_token = workflow.cursor.token if workflow and workflow.active else None
        self.proc=C.QProcess(self);self.proc.setProcessChannelMode(C.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.output);self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.error)
        for name in ('parallel_prepare_state.json','parallel_prepare_execute.json','execution_result.json','execution_progress.json'):
            (owner.run/name).unlink(missing_ok=True)
    def begin(self):
        self.proc.start(sys.executable,['-m','autolife_atlas_operations.parallel_prepare',
            '--root',str(self.owner.root),'--run',str(self.owner.run),'--token',self.token,'--kind',self.kind]+(['--side',self.side] if self.side else []))

    def output(self):
        raw=bytes(self.proc.readAllStandardOutput())
        if raw:
            with (self.owner.run/'execution.log').open('ab') as stream:stream.write(raw)
            if self.handed and not self._finished and getattr(self.owner,'motion',None) is self.proc:
                self.owner.status.setText(raw.decode(errors='replace').strip()[-250:])

    def error(self,error):
        if error==C.QProcess.FailedToStart:self.finished(-1,C.QProcess.CrashExit)

    def finished(self,*args):
        if self._finished:return
        self._finished=True;o=self.owner
        owned=(getattr(o,'motion',None) is self.proc if self.handed else getattr(o,'parallel_prepare',None) is self)
        try:
            if not owned:return  # A late callback cannot fail a newer attempt.
            try:self.output()
            except (OSError,RuntimeError) as exc:print('准备日志读取失败：'+str(exc),flush=True)
            if getattr(o,'parallel_prepare',None) is self:o.parallel_prepare=None
            if self.handed:o.motion_finished(*args)
            elif getattr(self,'on_idle_release',None) and o.workflow.active:
                try:state=json.loads((o.run/'parallel_prepare_state.json').read_text('utf8'))
                except (OSError,ValueError):state={}
                if state.get('token')==self.token and (state.get('status')=='released_idle' or
                        (state.get('idle_prepare_released') is True and not (o.run/'stop').exists())):
                    self.on_idle_release()
                else:o.workflow.fail(state.get('reason','清理准备未确认释放'))
            elif getattr(self,'side',None) and (
                    getattr(self,'cancelled',False) or not o.workflow.active
                    or getattr(self,'workflow_token',None) != o.workflow.cursor.token):
                callback=getattr(self,'after_release',None)
                if callback:C.QTimer.singleShot(0,callback)
            elif o.workflow.active:
                path=o.run/'execution_result.json'
                try:
                    record=json.loads(path.read_text('utf8'))
                    reason=record.get('reason','并行准备退出') if record.get('execution_id')==self.token else '并行准备回执缺失或不属于本次准备'
                except (ValueError,OSError):reason='并行准备退出'
                else:
                    recoverable=(record.get('execution_id')==self.token and record.get('idle_prepare_released') is True
                        and self.workflow_token==o.workflow.cursor.token and o.workflow.phase in ('scan','plan','confirm')
                        and not (o.run/'stop').exists() and not getattr(getattr(o,'mobile_reach',None),'active',False))
                    if recoverable:
                        o.status.setText('提前准备已释放，继续当前规划，执行前将重新准备')
                        o.controls()
                        return
                o.workflow.fail(reason)
            o.controls()
        finally:self.deleteLater()

    def select_arm(self,arm):
        if self.side=='pending' and arm in ('left','right'):
            atomic_json(self.owner.run/'early_prepare_arm.json',dict(token=self.token,arm=arm))
            self.side=arm

    def cancel_early(self,callback=None):
        if self.side and not self.handed and not self._finished:
            self.cancelled=True
            if callback is not None:self.after_release=callback
            atomic_json(self.owner.run/'early_prepare_cancel.json',dict(token=self.token))

    def release_idle(self,callback):
        if self._finished or self.handed:raise ValueError('准备会话已退出或已提交动作')
        self.on_idle_release=callback
        atomic_json(self.owner.run/'mobile_reach_control.json',dict(prepare_token=self.token,operation='finish_idle'))

    def submit(self,path,plan_id,product_id,*,execution_id=None):
        if self._finished or self.handed:raise ValueError('并行准备已经结束或提交')
        if self.proc.state()==C.QProcess.NotRunning:raise ValueError('并行准备进程已经退出')
        o=self.owner
        (o.run/'execution_result.json').unlink(missing_ok=True)
        atomic_json(o.run/'parallel_prepare_execute.json',dict(token=self.token,filename=path.name,
            plan_id=plan_id,product_id=product_id,execution_id=execution_id))
        self.handed=True;o.motion=self.proc;o.preparing=False;o.parallel_prepare=None
        o.execute.setEnabled(False);o.controls()


def prepare_manual(owner,token,retiring):
    """Start this request as soon as its predecessor releases the actuator lease."""
    owner.queued_prepare_token=token
    owner.queued_prepare_side=None
    def begin():
        if owner.queued_prepare_token!=token:return
        owner.queued_prepare_token=None
        if (owner.cancel_pending or owner.motion is not None or owner.blockers
                or owner.navigation.inflight or owner.studio.moving() or (owner.run/'stop').exists()):
            return
        try:
            start(owner,'grasp','pending',token)
            if owner.queued_prepare_side:
                owner.parallel_prepare.select_arm(owner.queued_prepare_side)
        except (OSError,ValueError,RuntimeError) as exc:
            owner.status.setText('提前准备未启动，继续原地规划：'+str(exc))
    if retiring is None:begin()
    else:retiring.cancel_early(begin)


def start(owner,kind,side=None,token=None):
    if getattr(owner,'parallel_prepare',None) is not None:raise ValueError('上一并行准备尚未退出')
    # 已有任务授权；独立识别/规划预览绝不调用此函数。
    pending=ParallelPrepare(owner,kind) if side is None and token is None else ParallelPrepare(owner,kind,side,token)
    owner.parallel_prepare=pending
    try:pending.begin()
    except Exception:
        if owner.parallel_prepare is pending:owner.parallel_prepare=None
        pending.deleteLater()
        raise
