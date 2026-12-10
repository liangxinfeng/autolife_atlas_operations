"""Image-space hints shared by contact and destination grounding. No robot I/O."""
import json
import cv2
import numpy as np

from requests import RequestException

from ..qwen_rules import array,ask,obj


def propose(qwen,image,box,instruction,sites=None):
    """Rank visible action sites on a crop and return original image coordinates."""
    h,w=image.shape[:2]
    x,y,r,b=np.clip(np.asarray(box,int),0,[w,h,w,h])
    if x>=r or y>=b:return []
    free_point = sites is None
    if free_point:
        sites=[np.array([[u-.015,v],[u+.015,v]])*[r-x,b-y]
               for v in (.25,.5,.75) for u in (.25,.5,.75)]
    if not len(sites):return []
    marked=cv2.resize(image[y:b,x:r],None,fx=2,fy=2)
    for i,site in enumerate(sites,1):
        a,end=np.rint(np.asarray(site)*2).astype(int)
        cv2.line(marked,a,end,(225,0,225),2)
        at=tuple(np.clip(a+[0,-4],[0,16],[marked.shape[1]-16,marked.shape[0]-1]))
        cv2.putText(marked,str(i),at,0,.65,(0,0,0),4)
        cv2.putText(marked,str(i),at,0,.65,(0,255,255),2)
    ok,jpeg=cv2.imencode('.jpg',marked)
    if not ok:return []
    prompt=(instruction+'。紫线是候选操作位置，数字是对应编号。观察紫线脚下的实际物体和周围空间，'
            '按最适合优先列出确实可用的编号。都不合适时返回空数组。')
    schema=obj(sites=array({'type':'integer','minimum':1,'maximum':len(sites)}))
    if free_point:
        coordinate={'type':'integer','minimum':0,'maximum':1000}
        schema=obj(point={'anyOf':[array(coordinate,2),{'type':'null'}]},**schema['properties'])
        prompt+=' 结合物体进入开口的方向，给出首选松爪点point，使用当前裁剪图[x,y]、0至1000；可位于编号之间。优先开口内部、可竖直进出的可见空位，看不清填null。'
    try:
        raw,finish=ask(qwen.endpoint,prompt,jpeg.tobytes(),100,
            schema,timeout=(2,12))
        if finish!='stop':return []
        reply=json.loads(raw)
        ranked=[(sites[i-1]+[x,y]).tolist() for i in dict.fromkeys(reply['sites'])
                if type(i) is int and 1<=i<=len(sites)]
        if free_point and reply.get('point') is not None:
            point=np.asarray(reply['point'],float)
            if point.shape==(2,) and np.all((point>=0)&(point<=1000)):
                pixel=(point/1000*[r-x,b-y]+[x,y]).tolist()
                ranked.insert(0,[pixel,pixel])
        return ranked
    except (RequestException,ValueError,KeyError,TypeError):return []


def release_point(lines,frame,camera,mouth,hull):
    """Intersect the proposed pixel ray with the measured mouth plane, inside the opening."""
    for line in lines:
        pixel=np.mean(line,axis=0).reshape(1,1,2)
        xy=cv2.undistortPoints(pixel,frame['K'],frame['D']).ravel()
        ray=camera[:3,:3]@np.r_[xy,1.]
        if abs(ray[2])<1e-8:continue
        t=(mouth[2]-camera[2,3])/ray[2]
        p=camera[:3,3]+t*ray
        if t>0 and cv2.pointPolygonTest(hull,tuple(p[:2]),True)>.015:return p
    return mouth
