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
        self.combined=False
        self.rechecking=False

    def observe(self, packet):
        if self.started:return
        self.started=True
        after=time.monotonic()
        if not _SLOT.acquire(blocking=False):
            self.details['reason']='视觉复核通道忙'
            self.result.set_result('unknown')
            return

        def check():
            from .inspection import active
            token=active.set(self.inspection)
            verdict='unknown'
            try:
                last_image=None
                for attempt in range(2):
                    since=time.monotonic() if attempt else after
                    if since-after>self.timeout_seconds-1.6:break
                    previous=self.details
                    if attempt:self.rechecking=True
                    details={'reason':'未收到本次动作后的新画面'}
                    try:
                        while time.monotonic()-since<.6:
                            jpeg,meta=decode_packet(packet.read_bytes())
                            if meta.get('received',0)>=since and meta['frame_id']!=previous.get('frame_id'):
                                details={'frame_id':int(meta['frame_id'])}
                                remaining=self.timeout_seconds-(time.monotonic()-after)-.8
                                goal=dict(self.goal,recheck=previous if attempt else None,previous_frame=last_image,
                                          review_timeout=min(12,max(.1,remaining)))
                                last_image=jpeg
                                verdict=assess(goal,jpeg,details)
                                break
                            time.sleep(.03)
                    except Exception as exc:
                        details['reason']='视觉复核失败：'+str(exc)[:120]
                    if attempt:
                        details['first_observation']=previous
                    self.details=details
                    if verdict!='unknown':break
            finally:
                active.reset(token)
                _SLOT.release()
                self.result.set_result(verdict)
        try:threading.Thread(target=check,daemon=True,name='atlas-interaction-review').start()
        except RuntimeError:
            self.details['reason']='视觉复核线程不可用'
            _SLOT.release()
            self.result.set_result('unknown')


class TransferEvidence:
    """One in-memory observation, consumed at the next paired RGB-D acquisition.
    Only a clearly relocated item can bypass the dedicated semantic review.
    """
    def __init__(self, request, frame, mask, view, goal):
        self.request=request
        self.frame=frame
        self.mask=mask
        self.view=view
        self.goal=goal

    def verified(self, previous, frame, view, cfg):
        import cv2
        import numpy as np
        from .basket_transfer import distances_to_boundary
        if (previous['request']!=self.request or frame['received']<previous['after']
                or frame['frame_id']==self.frame['frame_id'] or frame.get('depth_frozen')
                or self.mask.shape!=frame['depth'].shape
                or not np.allclose(view,self.view,atol=.005)):return False
        # Subsample both registered frames. Missing depth is never evidence of movement.
        take=np.s_[::4,::4]
        mask=self.mask[take].astype(bool)
        old=self.frame['depth'][take].astype(float)*cfg['depth_scale_m']
        now=frame['depth'][take].astype(float)*cfg['depth_scale_m']
        low,high=cfg['depth_range_m']
        valid=(old>low)&(old<high)&(now>low)&(now<high)
        a=self.frame['image'][take].astype(np.int16)
        b=frame['image'][take].astype(np.int16)
        diff=np.max(np.abs(a-b),axis=2)
        count=int(mask.sum())
        if count<16 or (valid&mask&(now>old+.008)&(diff>18)).sum()<count*.66:return False
        if np.mean(valid&(np.abs(old-now)>.028)&~mask)>.12:return False
        changed=valid&~mask&(now<old-.008)&(diff>18)
        y,x=np.where(changed)
        if len(x)<12:return False
        # Match appearance against the actual SAM pixels. Only newly occupied
        # pixels count, never lookalike contents present before this attempt.
        colors=a[mask]
        from scipy.spatial import cKDTree
        match=cKDTree(colors[::max(1,count//256)]).query(b[y,x],distance_upper_bound=31.)[0]<31.
        y,x=y[match],x[match]
        if len(x)<max(12,.24*count) or len(x)>1.7*count:return False
        uv=np.stack((4*x,4*y),axis=1).astype(float)
        ray=cv2.undistortPoints(uv.reshape(-1,1,2),frame['K'],frame['D']).reshape(-1,2)
        cloud=(np.c_[ray,np.ones(len(x))]*now[y,x,None])@view[:3,:3].T+view[:3,3]
        rim=np.asarray(self.goal['rim'],np.float32).reshape(-1,1,2)
        distance=distances_to_boundary(cloud,rim)
        return bool(np.percentile(distance,5)>.008 and np.median(cloud[:,2])<self.goal['mouth'][2])
