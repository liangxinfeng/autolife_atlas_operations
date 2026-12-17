"""完整URDF手指与名义平行开合包络；不把DM位置量当作URDF旋转角。"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def overhead_standoff(cfg):
    """Keep the open pads above a named pinch site before the vertical insertion."""
    return min(.075, float(cfg['pregrasp_m']))


def upright_grip(axis, up):
    """A near-vertical grip has no reliable horizontal tangent."""
    return np.linalg.norm(np.cross(axis,up)) < .42


def part_width(model,closing,up):
    """Measure a standing shaft across the actual jaw axis, independent of the body."""
    width=model['diameter_m']
    if not model.get('part_band') or not upright_grip(model['part_axis'],up):return width
    transverse=np.asarray(model['part_band'])@closing
    lo,hi=np.percentile(transverse,[3,97])
    return max(width,float(hi-lo))


def overhead_attitude(axis, up, yaw, offset=0.):
    """Cross an edge from above or a standing handle from the side."""
    from .bottle import horizontal_basis
    heading,_,up=horizontal_basis(up,yaw)
    tangent=np.asarray(axis,float)
    tangent=tangent-up*(tangent@up)
    length=np.linalg.norm(tangent)
    upright=upright_grip(axis,up)
    forward=heading if upright else tangent/length
    if forward@heading<0:forward=-forward
    forward=Rotation.from_rotvec(up*offset).apply(forward)
    side=np.cross(up,forward)
    # Approach a standing shaft from its side instead of pressing down on its end.
    pitch=np.deg2rad(12. if upright else 35.)
    tips=forward*np.cos(pitch)-up*np.sin(pitch)
    return np.column_stack((tips,side,np.cross(tips,side)))


@lru_cache(maxsize=4)
def _parts(path, stamp, side):
    import pinocchio as pin
    model=pin.buildModelFromUrdf(path)
    from .mesh_input import mesh_input
    frame='Link_'+side+'_Wrist_Lower_to_Gripper'
    prefixes=(frame+'_','Link_'+side+'_Gripper')
    with mesh_input(path) as geometry_path:
        # This extractor only returns wrist and jaw vertices. Leave the full
        # kinematic tree intact; the independent full-path collision guard
        # loads the complete robot separately.
        if hasattr(pin,'buildGeomFromUrdfString'):
            root=ET.parse(geometry_path).getroot()
            for link in root.findall('link'):
                for collision in link.findall('collision'):
                    if not ((link.get('name','')+'_').startswith(prefixes)
                            or collision.get('name','').startswith(prefixes)):
                        link.remove(collision)
                        continue
                    for mesh in collision.iter('mesh'):
                        name=mesh.get('filename','')
                        if name and '://' not in name and not Path(name).is_absolute():
                            mesh.set('filename',str(geometry_path.parent/name))
            geom=pin.buildGeomFromUrdfString(model,ET.tostring(root,encoding='unicode'),pin.GeometryType.COLLISION)
        else:
            geom=pin.buildGeomFromUrdf(model,str(geometry_path),pin.GeometryType.COLLISION)
    data=model.createData();gd=pin.GeometryData(geom);q=pin.neutral(model)
    pin.framesForwardKinematics(model,data,q)
    pin.updateGeometryPlacements(model,data,geom,gd,q)
    frame_id=model.getFrameId(frame)
    if frame_id>=model.nframes:raise ValueError('完整URDF缺少夹爪安装坐标系')
    wrist=data.oMf[frame_id];parts=[]
    for i,obj in enumerate(geom.geometryObjects):
        if not obj.name.startswith(prefixes):continue
        if not hasattr(obj.geometry,'vertices'):raise ValueError('完整夹爪碰撞几何必须提供可校验的网格')
        T=wrist.inverse()*gd.oMg[i]
        vertices=np.asarray(obj.geometry.vertices(),float)@T.rotation.T+T.translation
        parts.append((obj.name,vertices))
    fingers=[v for name,v in parts if '_Finger_' in name]
    if len(fingers)!=2:raise ValueError('完整URDF必须包含左右两根手指，不能只校验简化手掌')
    return tuple(parts)


def gripper_geometry(planner):
    cfg=planner.cfg;side=cfg['arm'].title();path=Path(cfg['urdf_path']).resolve()
    tool=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
    width=float(cfg['gripper_max_width_m'])
    key=(str(path),path.stat().st_mtime_ns,side,tuple(tool.ravel()),width)
    cached=getattr(planner,'_complete_gripper_geometry',None)
    if cached is not None and cached[0]==key:return cached[1]
    result=_contact_geometry(*key)
    planner._complete_gripper_geometry=(key,result)
    return result


def stl_vertices(path):
    raw=path.read_bytes()
    count=int.from_bytes(raw[80:84],'little')
    if not count or len(raw)!=84+50*count:raise ValueError('夹爪碰撞网格损坏')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    return np.frombuffer(raw[84:],dtype=dtype)['vertices'].reshape(-1,3).astype(float)


def _finger_mesh(root,path,link):
    collision=root.find("./link[@name='"+link+"']/collision")
    mesh=collision.find('geometry/mesh')
    vertices=stl_vertices(path.parent/mesh.attrib['filename'])*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
    vertices=np.unique(vertices,axis=0)
    origin=collision.find('origin')
    if origin is None:return vertices
    rotation=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return vertices@rotation.T+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')


@lru_cache(maxsize=12)
def _contact_geometry(filename,stamp,side,rotation,width):
    path=Path(filename);tool=np.asarray(rotation).reshape(3,3)
    if not 0<width<.2:raise ValueError('夹爪毫米开口范围无效')
    closing=tool[:,1];forward=tool[:,0]
    root=ET.parse(path)
    drive=root.find("./gripper_display/drive[@joint='Joint_"+side+"_Gripper']")
    envelope=drive.get('envelope') if drive is not None else None
    if envelope:
        # The S3 envelope already contains the convex hull of the articulated
        # tool. Only the two neutral finger meshes are needed for pad depths.
        from .pose_geometry import ModelGeometry
        frames=ModelGeometry(path).frames({})
        prefix='Link_'+side
        wrist=prefix+'_Wrist_Lower_to_Gripper'
        base=np.linalg.inv(frames[wrist])
        fingers=[]
        for label in ('Left','Right'):
            name=prefix+'_Gripper_'+label+'_Finger'
            finger=_finger_mesh(root,path,name)
            transform=base@frames[name]
            fingers.append(finger@transform[:3,:3].T+transform[:3,3])
        vertices=np.unique(stl_vertices(path.parent/envelope),axis=0)
        links=[el.get('name') for el in root.findall('link') if el.find('collision') is not None and
               (el.get('name','').startswith(prefix+'_Gripper') or el.get('name') in
                (wrist,prefix+'_FT_Sensor','Link_Camera_Gripper_'+side))]
    else:
        parts=_parts(filename,stamp,side)
        fingers=[v for name,v in parts if '_Finger_' in name]
        links=[n for n,_ in parts]
        # 实测的是平行夹爪0～最大开口。手指姿态采用完整模型零位；
        # 沿开合轴覆盖两端，形成整个开合扫掠包络，不猜测DM量对应的角度。
        center=float(np.mean([np.mean(v@closing) for v in fingers]));rows=[]
        for name,v in parts:
            rows.append(v)
            if '_Finger_' not in name:continue
            projection=v@closing-center;sign=1 if np.mean(projection)>0 else -1
            inner=float(np.min(sign*projection))
            for opening in (0.,width):
                rows.append(v+(sign*(opening/2-inner))*closing)
        points=np.concatenate(rows)
    # 平面距离的极值必然位于凸包顶点；只简化计算，不削小实体范围。
        vertices=points[ConvexHull(points).vertices]
    depths=np.concatenate([v@forward for v in fingers])
    result=dict(vertices=vertices,finger_start=float(depths.min()),finger_tip=float(depths.max()),
                method='s3_linkage_sweep' if envelope else 'full_urdf_parallel_jaw_sweep',links=links,max_width_m=width)
    return result


def contact_tcp(planner,physical_tcp,fraction=None):
    """低物体使用指腹前段，原来的手指转轴原点不能充当指腹接触点。"""
    g=gripper_geometry(planner)
    fraction=float(planner.cfg.get('low_object_finger_contact_fraction',.80) if fraction is None else fraction)
    if not .5<=fraction<=.95:raise ValueError('低物体指腹位置需在指长的50%～95%之间')
    forward=Rotation.from_quat(planner.cfg['T_wrist_tool_quat_xyzw']).as_matrix()[:,0]
    depth=g['finger_start']+fraction*(g['finger_tip']-g['finger_start'])
    tcp=np.asarray(physical_tcp,float)
    return tcp+forward*(depth-float(tcp@forward))
