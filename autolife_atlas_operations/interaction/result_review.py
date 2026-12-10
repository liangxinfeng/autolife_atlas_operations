"""Review the target using a fresh observation after the arm has cleared the scene."""
import re
import threading
import time
from concurrent.futures import Future

from ..live_overlay import decode_packet
from .basket_transfer import assess_containment


_SLOT = threading.BoundedSemaphore(1)


def assess(goal, jpeg, details=None):
    if not re.fullmatch(r'http://127\.0\.0\.1:\d+',goal['endpoint']):
        return 'unknown'
    if goal['relation']=='on':
        from .table_transfer import assess_table
        return assess_table(goal,jpeg,details if details is not None else {})
    if goal['relation']=='inside':return assess_containment(goal,jpeg,details)
    return 'unknown'


class ResultReview:
    # Frame acquisition plus the local visual request's connect/read timeouts.
    timeout_seconds=14.0

    def __init__(self, token, goal):
        self.token=token
        self.goal=goal
        self.inspection=None
        self.result=Future()
        self.details={}
        self.started=False
        self.repair_token=None

    def observe(self, packet):
        if self.started:return
        self.started=True
        after=time.monotonic()
        if not _SLOT.acquire(blocking=False):
            self.details['reason']='视觉复核通道忙'
            self.result.set_result('unknown')
            return

        def check():
            verdict='unknown'
            try:
                self.details['reason']='未收到本次动作后的新画面'
                while time.monotonic()-after<.5:
                    jpeg,meta=decode_packet(packet.read_bytes())
                    if meta.get('received',0)>=after:
                        self.details.pop('reason',None)
                        self.details['frame_id']=int(meta['frame_id'])
                        from .inspection import active
                        token=active.set(self.inspection)
                        try:verdict=assess(self.goal,jpeg,self.details)
                        finally:active.reset(token)
                        break
                    time.sleep(.03)
            except Exception as exc:
                self.details['reason']='视觉复核失败：'+str(exc)[:120]
            finally:
                _SLOT.release()
                self.result.set_result(verdict)
        try:threading.Thread(target=check,daemon=True,name='atlas-interaction-review').start()
        except RuntimeError:
            self.details['reason']='视觉复核线程不可用'
            _SLOT.release()
            self.result.set_result('unknown')
