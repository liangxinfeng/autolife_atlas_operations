"""Frame-local grip advice. No motion commands or persistent state."""
import math
import numpy as np

_POSTURE={'软褶横捏':'褶','横夹躺放物':'卧','侧夹直立物':'立','常规':'未知'}
GRIPS=('pinch','body','shell')
GRIP_PROMPT=(' 按物体在当前画面能否保持立体形状选抓法。薄壁易变形但能自立的空心器皿（纸杯、薄塑料杯、餐盒）选shell，'
             '用两指夹住侧壁。瓶罐、硬工具选body。只有软布、纸团、薄片、软包装等无固定形状的材料才选pinch。'
             '开口朝上、底部在桌面的器皿选侧夹直立物。')
FIELD={'type':'string','enum':list(_POSTURE)}
PROMPT=' 合爪方向看物体的当前结构。软材料有可捏的鼓包或褶皱时选软褶横捏，手指从局部凸起两侧合拢；其余目标横放选横夹躺放物，竖放选侧夹直立物，无法判断选常规。'


def advice(reply):
    """Read current suggestions and accept pre-upgrade observations on replay."""
    return reply.get('合爪方向',reply.get('物姿'))


def preference(code, mask, camera, intrinsics, center, up=(0.,0.,1.)):
    """Qwen chooses how the jaws close relative to the target, never a world angle."""
    if not isinstance(code,str):return None
    posture=_POSTURE.get(code,code)
    if posture not in ('立','卧','平','褶'):return None
    hint=dict(code=posture,top=posture!='立',yaw=0.,weight=0.)
    if code in _POSTURE:hint['direction']=code
    if posture=='立':
        return hint
    # Recover the horizontal heading perpendicular to the short image axis.
    # For round masks the eigenvalues coincide and the yaw vote vanishes.
    import cv2
    m=cv2.moments(np.asarray(mask,dtype=np.uint8),binaryImage=True)
    xx,xy,yy=m['mu20'],m['mu11'],m['mu02']
    if xx+yy<=0:return hint
    angle=.5*math.atan2(2*xy,xx-yy)
    view=np.asarray(camera)
    ray=np.asarray(center)-view[:3,3]
    image_dir=view[:3,:2]@(np.array([-math.sin(angle),math.cos(angle)])/np.diag(intrinsics)[:2])
    normal=np.cross(ray,image_dir)
    forward=normal-np.dot(normal,up)*np.asarray(up)
    if not np.isfinite(forward).all() or np.linalg.norm(forward[:2])<1e-8:
        return hint
    yaw=math.degrees(math.atan2(forward[1],forward[0]))
    hint.update(yaw=round((yaw+90)%180-90,2),weight=math.hypot(xx-yy,2*xy)/(xx+yy))
    return hint


def pick_preference(code,mask,frame,camera,center,up,cfg,*,from_container=False):
    """For a soft pinch inside a container prefer the same raised site as transfer."""
    hint=preference(code,mask,camera,frame['K'],center,up)
    if not hint or hint['code']!='褶' or np.shape(frame.get('depth'))!=mask.shape:
        return hint
    from .basket_transfer import surface
    try:
        pixels,cloud=surface(mask,frame,camera,cfg)
    except ValueError:
        return hint
    patch=raised_contact(pixels,cloud,mask.shape,up,None if from_container else center)
    if not patch:return hint
    hint=with_patch(hint,patch)
    if from_container:hint['contact_torso_m']=patch['contact'].tolist()
    return hint


def with_patch(hint,patch):
    return dict(hint,yaw=round(patch['yaw'],2),weight=patch['weight'],raised=True)


def raised_contact(uv,cloud,shape,up=(0.,0.,1.),center=None):
    """Estimate a short, raised pinch line on one contiguous piece of material."""
    import cv2
    if len(cloud)<3:return None
    heights=cloud@np.asarray(up)
    mid,upper=np.percentile(heights,[50,90])
    high=(heights>=upper)&(heights>mid)
    if high.sum()<3:return None
    u,v=uv.T
    zone=np.zeros(shape,np.uint8)
    zone[v[high],u[high]]=1
    n,labels,counts,_=cv2.connectedComponentsWithStats(zone)
    if n<2:return None
    region=cloud[labels[v,u]==1+np.argmax(counts[1:,cv2.CC_STAT_AREA])]
    if len(region)<3:return None
    # A standalone pick must not inherit the direction of a distant bulge.
    plane=region-np.outer(region@up,up)
    if center is not None:
        projected=center-np.dot(center,up)*np.asarray(up)
        if np.any((projected[:2]<plane[:,:2].min(0))|(projected[:2]>plane[:,:2].max(0))):return None
    site=region[np.argmin(np.linalg.norm(region-np.median(region,axis=0),axis=1))]
    variance,axes=np.linalg.eigh(np.cov(plane[:,:2].T))
    angle=math.degrees(math.atan2(*axes[::-1,-1]))
    return dict(contact=site,top=True,yaw=(angle+90)%180-90,
                weight=float(np.ptp(variance)/max(1e-10,variance.sum())))


def prefer(trials, hint):
    """Promote one existing pitch/yaw pair. Retain the original fallback order."""
    if not hint or not trials:
        return trials
    def score(pair):
        pitch,yaw=pair
        error=abs((yaw-hint['yaw']+90)%180-90)
        # Use the standard approach as the neutral pitch. A near-round
        # silhouette should not force the most oblique wrist first.
        tilt=abs(pitch-32) if hint['top'] else max(0,pitch-32)
        return hint['weight']*error + .55*tilt
    best=min(trials,key=score)
    return (best,*(p for p in trials if p!=best)) if best!=trials[0] else trials


def top_entries(inward,hint=None):
    """First align the jaws across the observed axis. Test both mirrored wrists."""
    yaws=[90*inward,0,-90*inward,45*inward]
    if hint and hint.get('weight') and hint.get('top',True):
        yaw=round(hint['yaw']/10)*10
        yaws.insert(0,yaw if yaw*inward>=0 else yaw+180*inward)
    return tuple((90,y) for y in dict.fromkeys(yaws))+(
        (75,90*inward),(68,40*inward),(65,20*inward),(58,55*inward),(55,0))


def transfer_trials(trials,hint,inward):
    """Try the original set first. Fill the gaps around the inward approach last."""
    ordered=prefer(trials,hint)
    if not hint:return ordered
    # A small rotation can recover a wrist near its joint limits. Keep the
    # common poses ahead of refinements, including the calibrated side entry.
    extra=((32,60*inward),(25,40*inward))
    return tuple(dict.fromkeys((*ordered,*extra)))


def transfer_headings(pick, drop, inward, hint):
    """Bridge lateral gaps in the wrist search; mirror both arms in base coordinates."""
    # A grip across the line between pickup and release should not make the
    # elbow fold back at either end. Bias the neutral heading toward both sites.
    angles = np.arctan2([pick[1], drop[1]], [pick[0], drop[0]])
    bias = float(np.clip(np.degrees(angles.mean()), -25., 25.))
    bridge = (38, round(28*inward + bias))
    options = ((33,32*inward),(20,40*inward),(24,62*inward),bridge)
    return prefer(options,hint)


def _surface_patches(cloud,lo,hi,center):
    """Compact measured neighbourhoods on the visible upper surface, nearest first."""
    from scipy.spatial import cKDTree
    inside=cloud[np.all((cloud>=lo)&(cloud<=hi),axis=1)]
    if len(inside)<4:return []
    mid=(lo+hi)*.5
    top=inside[inside[:,2]>=np.median(inside[:,2])]
    top=top[np.linalg.norm(top[:,:2]-center[:2],axis=1)<.055]
    tree=cKDTree(inside)
    best={}
    for group in tree.query_ball_point(top,.013):
        if len(group)<4:continue
        point=np.median(inside[group],axis=0)
        distance=np.linalg.norm(point[:2]-center[:2])
        if distance>.04:continue
        key=tuple(np.rint((point-mid)/.012))
        best.setdefault(key,(distance-.3*(point[2]-center[2]),point))
    return sorted(best.values(),key=lambda v:v[0])[:32]


def nearby_grasps(region,center,delta,inward,hint,clear):
    """Rank paired grip points and orientations within the observed instance.

    Work in base coordinates. Apply arm compensation once, after testing the
    visual target. Additional proposals never replace the ordinary search.
    """
    import cv2
    from scipy.spatial.transform import Rotation
    mask,view,K,D,cloud=region
    if len(cloud)<3:return []
    lo,hi=np.percentile(cloud,[5,95],axis=0)
    patches=_surface_patches(cloud,lo,hi,center) if hint and hint.get('top') else []
    reserve=(35,65*inward)
    if patches:
        observed=np.array([p for _,p in patches])
        angles=[(32,50*inward),(32,60*inward),(40,40*inward),(40,30*inward),
                (50,45*inward),(33,0),(50,0),reserve]
    else:
        size=hi-lo
        limit=min(.010,.18*min(size[:2]))
        rise=min(.012,.2*size[2],max(0.,hi[2]-center[2]-.1*size[2]))
        # Centreline first at both depths, then the two sides of that same strip.
        observed=center+np.array([[0,0,rise],[-limit,0,0],*(
            [-depth*limit,side*limit,rise] for depth in (1.,1.5) for side in (0,inward,-inward))])
        angles=prefer([(40,30*inward),(42,40*inward),(32,50*inward),(32,0)],hint)
    camera=(observed-view[:3,3])@view[:3,:3]
    uv=np.rint(cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,D)[0][:,0]).astype(int)
    rotations=Rotation.from_euler('ZY',[(yaw,pitch) for pitch,yaw in angles],degrees=True).as_matrix()
    choices=[]
    for j,(point,(u,v),depth) in enumerate(zip(observed,uv,camera[:,2])):
        if not (depth>0 and 0<=v<mask.shape[0] and 0<=u<mask.shape[1] and mask[v,u]):continue
        # Stay on the measured body. Missing depth only affects these optional proposals.
        if np.any(point<lo) or np.any(point>hi):continue
        pick=point+delta
        local=cloud-pick
        for i,(pair,rotation) in enumerate(zip(angles,rotations)):
            if patches:
                pitch,yaw=pair
                error=abs((yaw-hint['yaw']+90)%180-90)
                score=-patches[j][0]-.0006*hint['weight']*error-.00055*abs(pitch-35)
                choices.append((score,pick,pair,rotation))
                continue
            across=local@rotation
            # Prefer supported finger-pad contacts to clear paths through empty air.
            near=(np.abs(across[:,0])<.030)&(np.abs(across[:,2])<.020)
            if not near.any():continue
            support=1./(1.+(across[near,1]/.045)**2)
            score=(.9*len(support)+.1*support.sum())/len(cloud)-.02*i-2*np.linalg.norm(point-center)
            choices.append((score,pick,pair,rotation))
    ranked=[]
    # Re-evaluate the wider wrist heading on every measured patch when
    # there are too few ordinary candidates, without displacing any of them.
    for score,pick,pair,rotation in sorted(choices,key=lambda c:(c[2]==reserve,-c[0])):
        if any(np.allclose(pick,other,atol=1e-6) and pair==angle for other,angle in ranked):continue
        if clear(pick,rotation):
            ranked.append((pick,pair))
            if len(ranked)==(8 if patches else 4):break
    return ranked


def nearest(yaws,hint,base=0.):
    return min(yaws,key=lambda y:hint['weight']*abs((base+y-hint['yaw']+90)%180-90) + .15*abs(y))


def glyph(center,attitude,observed=None):
    """TCP, proximal phalanges and fingertips. A symbolic open jaw in metres."""
    forward,across=np.asarray(attitude)[:,:2].T
    center=np.asarray(center)
    heel=center-.055*forward
    span=.042*across
    points=[center,heel,heel-span,center-span,heel+span,center+span]
    if observed is not None:points.append(observed)
    return np.asarray(points)


def projected_grip(points,arm,preview=False):
    data=dict(points=points[:6],arm=arm,preview=preview)
    if len(points)>6:data['observed']=points[6]
    return data

