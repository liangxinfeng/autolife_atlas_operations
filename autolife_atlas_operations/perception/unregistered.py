"""Session-only RGB-D geometry. Enrollment is optional, evidence is not."""
import re
import uuid
import numpy as np
from .bottle import object_points,horizontal_basis,image_cropped,estimate,DepthQualityError,cylinder_foreground,foreground_at_support,SparseTargetDepth
from .core import unit
from .auto_grasp import CandidateUnavailable
from .object_extent import coherent_component,oriented_bounds,footprint_vertices,bbox


def target_id(item,session):
    if item.get('product'):return item['product']['id']
    return 'temporary_'+uuid.uuid5(uuid.NAMESPACE_URL,str(session)+':'+str(item['id'])).hex


def same_target(chosen,fresh,session):
    if fresh is None or chosen['id']!=fresh['id'] or target_id(chosen,session)!=target_id(fresh,session):return False
    if chosen.get('product'):return True
    # A nearest bounding box alone is not sufficient identity for unknown goods.
    a,b=chosen['mask'],fresh['mask']
    if a.shape!=b.shape or np.logical_and(a,b).sum()/max(1,np.logical_or(a,b).sum())<.65:return False
    x,y=np.asarray(chosen['feature']),np.asarray(fresh['feature'])
    return bool(np.dot(x,y)/max(1e-12,np.linalg.norm(x)*np.linalg.norm(y))>=.85)


def temporary_product(item,session):
    label=str(item.get('semantic_label','')).lower()
    words=set(re.findall(r'[a-z]+',label))
    if words&{'person','hand','arm','human','cat','dog','table','tabletop','chair'}:
        raise CandidateUnavailable('所选区域为人、动物或环境设施，请选择待抓物体')
    cylinder=bool(words&{'bottle','can'})
    return dict(id=target_id(item,session),name=item.get('name') or label or '未录入物品',
        temporary=True,geometry='cylinder' if cylinder else 'solid',category='beverage' if cylinder else 'general',
        dimension_source='multi_frame_rgbd',semantic_label=label)


def measured_bounds(points,up,camera):
    p=np.asarray(points,float);u,v,n=horizontal_basis(up)
    horizontal=np.median(p,axis=0)-camera;away=unit(horizontal-n*(horizontal@n));side=unit(np.cross(n,away))
    basis=np.column_stack([side,away,n]);local=p@basis
    low,high=np.percentile(local,[1,99],axis=0)
    return local,low,high,basis


def visible_surface(local,low,high,basis,camera,measured_support=False):
    """Certify measured extent, not shape class. Never invent hidden thickness."""
    width,depth,height=high-low
    def coverage(fraction):
        top=local[local[:,2]>high[2]-max(.008,height*fraction)]
        if len(top)<40:return None
        spans=np.diff(np.percentile(top[:,:2],[5,95],axis=0),axis=0)[0]
        if spans[0]>=width*.5 and spans[1]>=max(.006,depth*.65):
            return (spans/np.array([width,depth])).tolist()
        return None
    # Preserve the original flat-top path for boxes.
    for fraction in (.12,.30):
        spans=coverage(fraction)
        if spans is not None:
            return dict(surface_evidence='visible_top',surface_coverage=spans)
    # A single PCA normal describes a plane, not a wrinkled or tilted object.
    # Check actual upper surface patches instead of requiring the whole cloud
    # (including vertical sides) to have a horizontal best-fit plane.
    view=np.asarray(camera)@basis-(low+high)*.5
    elevation=float(np.degrees(np.arcsin(np.clip(view[2]/max(1e-9,np.linalg.norm(view)),-1,1))))
    singular=np.linalg.svd(local-np.median(local,axis=0),compute_uv=False)
    volume=float(singular[-1]/max(singular[1],1e-9))
    thickness=float(singular[-1]/np.sqrt(len(local)))
    support=upper_surface_support(local,low,high) if measured_support or (elevation>=45 and volume>=.20 and thickness>=.004) else None
    if support is not None:
        return dict(surface_evidence='irregular_visible_surface',**support,
                    view_elevation_deg=elevation,surface_volume_ratio=volume)
    # The two measured sides can locate a grasp even when the top is occluded.
    if np.all(high>low):
        left=local[local[:,0]<=low[0]+.08*width,1:]
        right=local[local[:,0]>=high[0]-.08*width,1:]
        if min(len(left),len(right))>=12:
            a,b=np.percentile(left,[5,95],axis=0);c,d=np.percentile(right,[5,95],axis=0)
            overlap=(np.minimum(b,d)-np.maximum(a,c))/(high-low)[1:]
            patch_area=min(np.linalg.eigvalsh(np.cov((patch/(high-low)[1:]).T))[0] for patch in (left,right))
            if np.all(overlap>=.55) and patch_area>.01:
                return dict(surface_evidence='opposed_side_patches',surface_coverage=overlap.tolist())
    return dict(surface_evidence='visible_face')


def upper_surface_support(local,low,high):
    """Bounded local PCA; evidence points only, no filling unseen geometry.

    Consistent upper-facing patches must span both horizontal dimensions.
    Keeping the lower 30% out avoids accepting a table fringe as the top of
    the object. A broad noisy wall cannot pass the local planarity test.
    """
    from scipy.spatial import cKDTree
    if len(local)<80:return None
    centers=local[np.linspace(0,len(local)-1,min(512,len(local)),dtype=int)]
    distances,neighbors=cKDTree(local).query(centers,k=24)
    patches=local[neighbors]
    patches=patches-patches.mean(axis=1,keepdims=True)
    values,axes=np.linalg.eigh(np.einsum('nki,nkj->nij',patches,patches)/24)
    good=(centers[:,2]>high[2]-(high[2]-low[2])*.70)
    good&=(distances[:,-1]<=.015)&(values[:,1]>1e-8)
    good&=(values[:,0]/np.maximum(values[:,1],1e-12)<.25)&(np.abs(axes[:,2,0])>=.65)
    if good.sum()<max(40,len(centers)*.20):return None
    spans=np.ptp(np.percentile(centers[good,:2],[5,95],axis=0),axis=0)
    if np.any(spans<np.maximum(.006,(high-low)[:2]*.50)):return None
    return dict(surface_coverage=(spans/(high-low)[:2]).tolist(),
                upper_surface_fraction=float(good.mean()),upper_surface_patches=int(good.sum()))


def estimate_temporary(frame,mask,T,up,template,cfg,reference=None):
    cropped=image_cropped(mask)
    if cropped:
        if template['geometry']=='cylinder':
            if reference is None:return estimate_visible_cylinder(frame,mask,T,up,template,cfg)
            return estimate_partial(frame,mask,T,up,template,cfg,reference)
        if reference and reference.get('geometry')==template['geometry']:
            try:return estimate_partial(frame,mask,T,up,template,cfg,reference)
            except DepthQualityError:pass  # Re-measure the visible object when the prior does not fit.
    points,pixels,bounds=object_points(frame,mask,T,cfg,False)
    if template['geometry']=='cylinder':
        foreground=cylinder_foreground(points,pixels,up)
        foreground_ratio=float(foreground.mean())
        points,pixels=points[foreground],pixels[foreground]
        local,low,high,basis=measured_bounds(points,up,T[:3,3]);width,depth,height=high-low
        body=local[(local[:,2]>low[2]+height*.18)&(local[:,2]<low[2]+height*.7)]
        if len(body)<80:raise SparseTargetDepth('未录入瓶身中央深度不足')
        width=float(np.diff(np.percentile(body[:,0],[.5,99.5]))[0]+.002)
        if not np.isfinite(width) or width<=0 or not .04<=height<=.4:
            raise DepthQualityError(f'瓶身几何不通过：实测直径{width*1000:.1f}mm、高{height*1000:.1f}mm')
        product={**template,'diameter_m':width,'height_m':float(height),'depth_m':width}
        center,stats=estimate(frame,mask,T,up,product,cfg,observed=(points,pixels,bounds,foreground_ratio))
    else:
        try:
            center,stats,points,pixels=solid_observation(frame,mask,T,up,template,cfg,points,pixels)
        except DepthQualityError as error:
            if 'K' not in frame or 'D' not in frame:raise
            from .supported_outline import estimate_outline
            try:center,stats,points,pixels=estimate_outline(frame,mask,T,up,template,cfg,points,pixels)
            except SparseTargetDepth:raise
            except DepthQualityError as outline_error:
                raise DepthQualityError(f'{error}；轮廓复核：{outline_error}') from outline_error
        product=stats['temporary_product']
    # 瓶身已有专用上下边界校验；普通物体则已通过主体、上表面和
    # 实测支撑面估计。不能再要求图像分割的上下边缘都有深度：纸巾的
    # 薄边/皱褶易缺深度，而图像竖直方向也不等于机器人重力方向。
    # 保留可见边缘覆盖作诊断，不用它否决有效的三维主体抓点。
    ys=pixels[:,1];y0,y1=bounds;span=max(1,y1-y0)
    stats['image_vertical_depth_coverage']=[float((v-y0)/span) for v in np.percentile(ys,[1,99])]
    stats.update(temporary_product=product,dimension_source='multi_frame_rgbd')
    if cropped:
        # A clipped U-shaped outline can leave its bounding-box midpoint in air.
        # Pick an observed contact and express the same footprint about that point.
        import cv2
        camera=(center-T[:3,3])@T[:3,:3]
        uv=cv2.projectPoints(camera[None],np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0].ravel()
        x,y=np.rint(uv).astype(int)
        if not (0<=y<mask.shape[0] and 0<=x<mask.shape[1] and mask[y,x]):
            contact=points[np.argmin(np.linalg.norm(points-center,axis=1))]
            shift=center-contact
            axes=np.asarray(product['bbox_axes_torso'])
            vertices=np.asarray(product['footprint_vertices_torso'])+shift
            product['footprint_vertices_torso']=(vertices-np.outer(vertices@axes[:,2],axes[:,2])).tolist()
            extents=np.asarray(product['bbox_extents_m'])+2*np.abs(shift@axes)
            product['bbox_extents_m']=extents.tolist()
            stats['collision_height_m']=float(extents[2])
            center=contact
            stats['center_source']='observed_face_contact'
        return visible_solid_result(center,stats,frame)
    return center,stats


def visible_solid_result(center,stats,frame):
    # Measured extents describe the visible part only. Keep them out of the
    # full-view dimension cache and do not infer the hidden base for placement.
    product=stats['temporary_product']
    stats.update(image_cropped=True,placement_bottom_observed=False,
                 dimension_source='visible_solid_rgbd',sparse_target=True,
                 frame_id=int(frame['frame_id']))
    # Use the measured height only when the support and upper surface were seen.
    # Otherwise reserve the existing partial-object envelope for the unseen end.
    measured=(stats.get('height_source')=='measured_support_to_top'
              and (stats.get('measured_support') or {}).get('source')=='local_rgbd_plane'
              and stats.get('surface_evidence') in ('visible_top','irregular_visible_surface'))
    bound=product['height_m'] if measured else max(.4,product['height_m'])
    product.update(partial_geometry=True,dimension_source='visible_solid_rgbd',
                   placement_bottom_observed=False,height_upper_bound_m=bound)
    return center,stats


def solid_observation(frame,mask,T,up,template,cfg,points,pixels):
    """用可见表面确定横向轮廓，用邻近实测支撑面补全被遮挡的底部。

    不再要求表面起伏达到25mm；纸团俯视时的起伏并不是物体总高度。
    未测到桌面时沿用可见范围，不凭商品名伪造厚度或桌面。
    """
    keep=coherent_component(points);points=points[keep];pixels=pixels[keep]
    local,low,high,basis=oriented_bounds(points,up);width,depth,span=high-low;visible_low=low.copy()
    if (not np.isfinite([width,depth,span]).all() or width<0 or depth<0 or span<0
            or max(width,depth,span)>.45):
        raise DepthQualityError(f'物体几何无效或深度混入背景：宽{width*1000:.1f}、深{depth*1000:.1f}、可见高度{span*1000:.1f}毫米')
    center=basis@((low+high)*.5);height=float(span);surface=None
    if span<float(cfg.get('low_object_height_m',.10)) and frame.get('depth') is not None:
        from .low_object_grasp import observe_support
        observed=observe_support(frame,mask,T,{**template,'height_m':height},center,up,cfg)['low_object_support']
        if observed['source']=='local_rgbd_plane':
            count=len(points)
            points,pixels=foreground_at_support(points,pixels,observed)
            if len(points)!=count:
                local,low,high,basis=oriented_bounds(points,up)
                width,depth,span=high-low
                visible_low=low.copy();center=basis@((low+high)*.5)
            normal=np.asarray(observed['normal']);axis=basis[:,2]
            # 用当前物体中心的水平位置求支撑面高度，兼容腰倾与轻微桌面倾斜。
            bottom=(observed['offset']-float(normal@(center-axis*(center@axis))))/float(normal@axis)
            measured=points@normal-observed['offset']
            noise=max(.001,float(observed['fit_residual_mm'])/1000.)
            if np.percentile(measured,95)<=3*noise:
                raise DepthQualityError('分割区域深度与桌面无法区分，尚未测到可供指尖夹取的凸起')
            # 台面只能扩充底部包络，不能向上裁掉已经看到的物体。
            low[2]=min(low[2],bottom);height=float(high[2]-low[2]);center=basis@((low+high)*.5)
            surface={**observed,'center':center.tolist()}
    evidence = (visible_surface(local, visible_low, high, basis, T[:3,3], measured_support=surface is not None)
                if min(width, depth, height) > 1e-6 else dict(surface_evidence='visible_face'))
    single_face = evidence['surface_evidence'] == 'visible_face'
    if single_face:
        if 'depth' not in frame or 'K' not in frame:
            raise DepthQualityError('单面定位需要配对的轮廓和深度')
        # Use a point that actually belongs to the observed face. Do not aim
        # behind it based on an invented centre of mass or hidden thickness.
        # A silhouette on a continuous wall can return the same plane on both
        # sides of its outline. Reject that background only when it is observed.
        from .sparse_target import observe_region
        _, _, _, ring, _ = observe_region(frame, mask, T, up, cfg)
        target = np.median(points, axis=0)
        if len(ring) >= 12:
            _, _, axes = np.linalg.svd(points-target, full_matrices=False)
            residual = np.abs((points-target) @ axes[-1])
            if np.percentile(residual, 90) < .003 and np.mean(np.abs((ring-target) @ axes[-1]) < .005) > .85:
                raise DepthQualityError('轮廓内外为同一连续表面，未定位到独立物体')

        center = points[np.argmin(np.linalg.norm(points - target, axis=1))]
        offset = (points - center) @ basis
        # The short projection of a face seen edge-on is not a jaw opening.
        # Reserve a square horizontal contact envelope for the unobserved side.
        observed = 2 * np.max(np.abs(np.percentile(offset, [1, 99], axis=0)), axis=0)
        lateral = max(observed[:2])
        if not np.isfinite(lateral) or lateral <= 0:
            raise DepthQualityError('轮廓内无可定位的有限横向区域')
        width = depth = float(lateral)
        height = max(float(observed[2]), float(height))
        if height < .001:
            height = float(lateral)  # Unseen extent reserved for clearance only.
        corners = np.array([[-1,-1],[-1,1],[1,1],[1,-1]]) * lateral / 2
        vertices = corners @ basis[:, :2].T
    else:
        vertices = footprint_vertices(points,up,center)
    product={**template,'diameter_m':float(width),'height_m':height,'depth_m':float(depth),
        'bbox_axes_torso':basis.tolist(),'bbox_extents_m':[float(width+.004),float(depth+.004),height],
        'footprint_vertices_torso':vertices.tolist()}
    stats=dict(observed_height_mm=height*1000,visible_surface_span_mm=float(span*1000),geometry='solid',
        height_source='measured_support_to_top' if surface else 'observed_object_midpoint',
        center_source='coherent_oriented_body_bounds',image_cropped=False,points=len(points),
        depth_component_ratio=float(keep.mean()),temporary_product=product,**evidence)
    if single_face:
        stats.update(center_source='observed_face_contact', sparse_target=True, frame_id=int(frame['frame_id']),
                     height_source='visible_face_extent', placement_bottom_observed=surface is not None)
        product['dimension_source'] = 'visible_face_envelope'
    if surface:stats['measured_support']=surface
    return center,stats,points,pixels


def estimate_partial(frame,mask,T,up,template,cfg,reference):
    """Fresh visible-part target, with full-view reference for hidden extent."""
    if reference.get('geometry')!=template['geometry']:raise DepthQualityError('物体形状与近期完整观察不一致')
    product={**template,**{k:reference[k] for k in ('diameter_m','height_m','depth_m')},
             'geometry_reference':'recent_full_view','reference_age_s':reference['reference_age_s']}
    if product['geometry']=='cylinder':center,stats=estimate(frame,mask,T,up,product,cfg)
    else:
        from .object_geometry import estimate_object
        center,stats=estimate_object(frame,mask,T,up,product,cfg)
    if stats['observed_height_mm']/1000>product['height_m']+.015:
        raise DepthQualityError('当前可见尺寸超过完整观察记录，物体可能改变，请重新完整观察')
    stats.update(temporary_product=product,image_cropped=True,geometry_reference='recent_full_view',
                 dimension_source='recent_full_view_with_live_depth',height_source='visible_part_midpoint')
    return center,stats


def visible_cylinder_edges(frame,mask,T,up,points,pixels,body):
    """在图像中沿瓶身竖直轴判断裁切部位；瓶盖碰边不等于指间瓶身被裁切。"""
    import cv2
    center=np.median(points,axis=0)
    probe=np.array([center,center+np.asarray(up)*.01])
    camera=(probe-T[:3,3])@T[:3,:3]
    projected=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0][:,0,:]
    direction=projected[1]-projected[0];length=np.linalg.norm(direction)
    if length<.5:raise DepthQualityError('视线过于接近瓶身竖轴，无法确认可见夹取横截面')
    direction/=length
    yy,xx=np.where(mask);axis=np.c_[xx,yy]@direction
    edge=(xx<2)|(xx>=mask.shape[1]-2)|(yy<2)|(yy>=mask.shape[0]-2)
    clipped=axis[edge];low,high=np.percentile(axis,[.5,99.5]);span=high-low
    return dict(bottom_observed=not bool(np.any(clipped<low+.2*span)),
                top_observed=not bool(np.any(clipped>high-.2*span)),
                boundary_pixels=int(edge.sum()))


def estimate_visible_cylinder(frame,mask,T,up,template,cfg):
    """没有尺寸历史也能按实测可见瓶身夹取；未见高度只作为保守包络上界。"""
    points,pixels,bounds=object_points(frame,mask,T,cfg,dense=False)
    keep=cylinder_foreground(points,pixels,up)
    points,pixels=points[keep],pixels[keep]
    local,low,high,basis=measured_bounds(points,up,T[:3,3]);height=float(high[2]-low[2])
    body=(local[:,2]>low[2]+height*.18)&(local[:,2]<low[2]+height*.70)
    if body.sum()<80:raise DepthQualityError('可见瓶身中央有效深度不足')
    evidence=visible_cylinder_edges(frame,mask,T,up,points,pixels,body)
    # 瓶盖只有侧边出画面时，仍可用实测水平顶面确定顶部高度，不能仅凭碰边就猜一个大包络。
    top=local[local[:,2]>high[2]-.004]
    if len(top)>=40:
        values,vectors=np.linalg.eigh(np.cov(top.T))
        spans=np.ptp(np.percentile(top[:,:2],[5,95],axis=0),axis=0)
        if min(spans)>=.012 and abs(vectors[2,0])>=.90 and np.sqrt(max(0.,values[0]))<=.002:
            evidence.update(top_observed=True,top_evidence='measured_cap_plane',
                cap_points=len(top),cap_plane_residual_mm=float(np.sqrt(max(0.,values[0]))*1000))
    width=float(np.diff(np.percentile(local[body,0],[.5,99.5]))[0]+.002)
    if not np.isfinite(width) or width<=0 or not .04<=height<=.4:
        raise DepthQualityError(f'可见瓶身实测直径{width*1000:.1f}mm、高{height*1000:.1f}mm不在支持范围')
    product={**template,'diameter_m':width,'height_m':height,'depth_m':width,
             'dimension_source':'partial_current_rgbd','partial_geometry':True,
             'height_upper_bound_m':.4,'placement_bottom_observed':evidence['bottom_observed']}
    center,stats=estimate(frame,mask,T,up,product,cfg,observed=(points,pixels,bounds,float(keep.mean())))
    product['height_m']=stats['observed_height_mm']/1000.
    if evidence['bottom_observed'] and evidence['top_observed']:
        product['height_upper_bound_m']=min(.4,product['height_m']+.005)
    stats.update(temporary_product=product,image_cropped=True,dimension_source='partial_current_rgbd',
                 height_source='visible_bottle_midpoint',partial_evidence=evidence)
    return center,stats


def combine_product(template,samples):
    if not samples:raise ValueError('当前目标没有通过几何校验的 RGB-D 观测')
    products=[s[1]['temporary_product'] for s in samples]
    if any(p['id']!=template['id'] or p['geometry']!=template['geometry'] for p in products):
        raise ValueError('临时物品数据不一致，请重新识别')
    dimensions=np.array([[p[k] for k in ('diameter_m','height_m','depth_m')] for p in products])
    if not np.isfinite(dimensions).all() or np.any(dimensions<=0):raise ValueError('物体尺寸数据无效')
    reference=None
    if any('bbox_axes_torso' in p for p in products):
        if not all('bbox_axes_torso' in p for p in products):raise ValueError('物体包络数据不完整')
        axes=[bbox(p)[0] for p in products];directions=np.array([a[:,0] for a in axes])
        reference=axes[int(np.argmin(np.arccos(np.clip(np.abs(directions@directions.T),0,1)).sum(axis=1)))]
        for i,p in enumerate(products):
            vertices=np.asarray(p['footprint_vertices_torso'],float)
            if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<3 or not np.isfinite(vertices).all():
                raise ValueError('物体轮廓数据无效')
            span=np.ptp(vertices@reference,axis=0)
            dimensions[i,[0,2]]=span[:2]
    from .multiframe import consensus_indices
    indices=consensus_indices([s[0] for s in samples],dimensions[:,1])
    raw_spread=np.ptp(dimensions,axis=0)*1000
    observed=len(samples);samples=[samples[i] for i in indices];products=[products[i] for i in indices]
    dimensions=dimensions[indices];median=np.median(dimensions,axis=0)
    result={**template,**dict(zip(('diameter_m','height_m','depth_m'),map(float,median))),
            'dimension_frames':len(samples),'dimension_observed_frames':observed,'dimension_inlier_indices':indices,
            'dimension_fusion':'common_axes_majority','dimension_raw_spread_mm':raw_spread.tolist(),
            'dimension_spread_mm':(np.ptp(dimensions,axis=0)*1000).tolist()}
    if any(p.get('dimension_source') == 'visible_face_envelope' for p in products):
        result['dimension_source'] = 'visible_face_envelope'
    partial=[bool(p.get('partial_geometry')) for p in products]
    if any(partial):
        if not all(partial):raise ValueError('完整与局部观测混合，请停稳后重新规划')
        result.update(partial_geometry=True,dimension_source=products[0]['dimension_source'],
            height_upper_bound_m=max(p['height_upper_bound_m'] for p in products),
            placement_bottom_observed=all(p.get('placement_bottom_observed',False) for p in products))
    references=[s[1].get('geometry_reference') for s in samples]
    if any(references):
        if not all(v=='recent_full_view' for v in references):raise ValueError('完整与局部观测混合，请停稳后重新规划')
        result.update(geometry_reference='recent_full_view',dimension_source='recent_full_view_with_live_depth')
    if reference is not None:
        center=np.median([s[0] for s in samples],axis=0);cloud=[];heights=[]
        for p,(c,_) in zip(products,samples):
            vertices=np.asarray(p['footprint_vertices_torso']);cloud.extend((vertices+c-center)@reference)
            heights.append(abs((c-center)@reference[:,2])+p['height_m']/2)
        cloud=np.asarray(cloud);extent=np.r_[2*np.max(np.abs(cloud[:,:2]),axis=0)+.004,2*max(heights)]
        result.update(bbox_axes_torso=reference.tolist(),bbox_extents_m=extent.tolist())
        from .local_contact import merged_footprint
        result['measured_footprint_torso']=merged_footprint(products,[s[0] for s in samples],center,reference[:,2])
        if all(stats.get('surface_evidence') in ('measured_midbody_and_silhouette','measured_midsection','visible_top','irregular_visible_surface') for _,stats in samples):
            result['grasp_outline_measured']=True
    return result
