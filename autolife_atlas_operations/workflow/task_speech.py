"""Qt异步语音步骤：不阻塞界面；完成才推进，停止取消本次音频。"""
from autolife_atlas_operations.bundle_layout import location
import sys
import logging
from collections import deque
import json,os,signal,time
from pathlib import Path
from PyQt5 import QtCore as C

CLEANUP_LINES={
    'scan':'我来看看桌上有哪些东西需要收拾。',
    'move':'我挪一下位置，从另一侧够这件物品。',
    'empty':'这次没有取走物品。',
}

class TaskSpeech(C.QObject):
    completed=C.pyqtSignal(str,bool,str)
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.proc=None;self.token=None
        self.cue_step=None;self.cues=set();self.last_cue=float('-inf')
    def announce(self,step,event):
        if self.cue_step!=step:
            self.cue_step=step;self.cues.clear()
        if event in self.cues:return
        self.cues.add(event)
        now=time.monotonic()
        if self.proc is not None or now-self.last_cue<5.:return
        from .task_tts_worker import cache_key
        text=CLEANUP_LINES[event]
        if not ((location(self.owner.root, 'data/voices')/(cache_key(text)+'.wav')).is_file() or
                (location(self.owner.root, 'models/task_tts/models/hifigan_v2.onnx')).is_file()):
            return
        try:self.start('cleanup-cue',text)
        except (OSError,ValueError,RuntimeError):return
        self.last_cue=now
    def stop_announcement(self):
        if self.token=='cleanup-cue':self.stop()
    def start(self,token,text):
        self.stop();self.token=token
        from .task_tts_worker import cache_key
        cache_key(text)
        p=C.QProcess(self);self.proc=p
        p.setProperty('speech_request',json.dumps(dict(text=text,kind='cue' if token=='cleanup-cue' else 'custom'),ensure_ascii=False).encode())
        p.finished.connect(self._finished)
        p.errorOccurred.connect(self._error)
        p.started.connect(self._started)
        p.setProgram('/usr/bin/setsid');p.setArguments([sys.executable,str(Path(__file__).with_name('task_tts_worker.py')),'--root',str(self.owner.root)])
        p.start()

    def _started(self):
        p=self.sender()
        if p is not self.proc:
            self.terminate(p)
            return
        p.write(p.property('speech_request'));p.closeWriteChannel()

    def _finished(self,code,status):
        p=self.sender()
        if p is self.proc:self.finish(p,self.token,code)
        else:p.deleteLater()

    def _error(self,error):
        p=self.sender()
        if error==C.QProcess.FailedToStart:
            if p is self.proc:self.finish(p,self.token,-1)
            else:p.deleteLater()

    def finish(self,p,token,code):
        if p is not self.proc:return
        self.proc=None;self.token=None
        error=bytes(p.readAllStandardError()).decode(errors='replace')[-600:]
        p.deleteLater();self.completed.emit(token,code==0,'播报完成' if code==0 else '语音播报失败：'+error)
    def stop(self):
        p=self.proc;self.proc=None;self.token=None
        if p is not None:
            self.terminate(p)

    @staticmethod
    def terminate(p):
        pid=int(p.processId())
        if pid>0:
            try:os.killpg(pid,signal.SIGTERM)
            except ProcessLookupError:p.kill()  # setsid尚未建组时，只结束自己的子进程


class ResultSpeech(TaskSpeech):
    """Deliver confirmed workflow results in order through the shared body speaker."""
    def __init__(self,owner):
        super().__init__(owner)
        self.pending=deque()
        self.recent=deque(maxlen=32)
        self.completed.connect(self._next_result)

    def enqueue(self,receipt,text):
        if receipt in self.recent or any(key==receipt for key,_ in self.pending):
            return
        self.recent.append(receipt)
        # A finished loop supersedes any queued directions about its next trip.
        if receipt.endswith('/done'):
            prefix=receipt.removesuffix('/done')+':'
            self.pending=deque((key,line) for key,line in self.pending
                               if not (key.startswith(prefix) and key.endswith('/released')
                                       and line!='这趟的物品已放入垃圾桶。'))
        self.pending.append((receipt,text))
        self._play_next()

    def _play_next(self):
        while self.pending and self.proc is None:
            receipt,text=self.pending.popleft()
            try:
                self.start(receipt,text)
            except (OSError,RuntimeError,ValueError) as exc:
                logging.getLogger(__name__).warning('结果播报未启动：%s',exc)

    def _next_result(self,receipt,ok,detail):
        if not ok:
            logging.getLogger(__name__).warning('结果播报失败：%s',detail)
        self._play_next()

    def clear(self):
        self.pending.clear()
        self.stop()
