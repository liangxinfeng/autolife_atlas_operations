"""Retiming for planned transfer paths, with unchanged joint-space curves."""
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import brentq, minimize

from control_center_joint_control.joint_definitions import ALL_JOINTS
from .teaching_motion import limits


class PathTime:
    """Invert the integral of a positive spline to sample the original path."""

    def __init__(self, rate, integral, start, end):
        self.rate = rate
        self.integral = integral
        self.start = start
        self.span = end - start
        self.reference_grid = np.linspace(start, end, 65)
        self.time_grid = integral(self.reference_grid)
        self.offset = float(self.time_grid[0])
        self.duration = float(self.time_grid[-1] - self.offset)
        self.rate_slope = rate.derivative()
        self.rate_curvature = rate.derivative(2)

    def progress(self, original):
        if original <= 0.: return 0.
        if original >= 1.: return 1.
        reference = self.start + original*self.span
        return float(np.clip((self.integral(reference)-self.offset)/self.duration, 0., 1.))

    def at(self, progress, order):
        target = self.offset + progress * self.duration
        grid = self.reference_grid
        if progress <= 0.:
            reference = self.start
        elif progress >= 1.:
            reference = grid[-1]
        else:
            times = self.time_grid
            index = min(len(grid)-2, max(0, int(np.searchsorted(times, target))-1))
            lo, hi = grid[index:index+2]
            reference = lo + (hi-lo)*(target-times[index])/(times[index+1]-times[index])
            for _ in range(3):
                error = float(self.integral(reference))-target
                if abs(error) <= 1e-10:
                    break
                reference = float(np.clip(reference-error/float(self.rate(reference)), lo, hi))
            if abs(float(self.integral(reference))-target) > 1e-10:
                reference = brentq(lambda q: float(self.integral(q))-target, lo, hi, xtol=1e-11)
        original = float(np.clip((reference-self.start)/self.span, 0., 1.))
        if not order:
            return original, ()
        rate = float(self.rate(reference))
        slope = float(self.rate_slope(reference)) if order >= 2 else 0.
        curvature = float(self.rate_curvature(reference)) if order >= 3 else 0.
        return original, (rate, slope, curvature)


@lru_cache(maxsize=24)
def bernstein_transform(size):
    degree = size - 1
    return np.array([[math.comb(i,k)/math.comb(degree,k) if k <= i else 0.
                      for k in range(size)] for i in range(size)])


def nonnegative(poly):
    """Certify a polynomial inequality on [0,1] using Bernstein enclosures."""
    coeff = poly.coef
    stack = [(bernstein_transform(len(coeff)) @ coeff, 0)]
    while stack:
        controls, depth = stack.pop()
        rounding = max(1., float(np.max(np.abs(controls)))) * 1e-10
        if min(controls) >= rounding:
            continue
        if depth == 10 or min(controls[0], controls[-1]) < rounding:
            return False
        left, right = [controls[0]], [controls[-1]]
        mids = controls
        while len(mids) > 1:
            mids = (mids[:-1] + mids[1:])*.5
            left.append(mids[0])
            right.append(mids[-1])
        stack.extend(((np.array(left), depth+1), (np.array(right[::-1]), depth+1)))
    return True


def _affine(coeff, origin, scale):
    """Horner composition p(origin + scale*u), one joint per column."""
    out=np.zeros_like(coeff,dtype=float)
    out[0]=coeff[-1]
    for row in coeff[-2::-1]:
        out[1:]=out[1:]*origin+out[:-1]*scale
        out[0]=out[0]*origin+row
    return out


def _times_clock(joints, clock):
    out=np.zeros((len(joints)+len(clock)-1,joints.shape[1]))
    for i,value in enumerate(clock):
        out[i:i+len(joints)] += value*joints
    return out


def certify(rate, segments, edges, caps, active):
    """Same Bernstein bounds, sharing the clock and polynomial basis across joints."""
    breaks=PPoly.from_spline(rate)
    deriv=np.polynomial.polynomial.polyder
    for segment,start,end in zip(segments,edges[:-1],edges[1:]):
        cuts=np.unique(np.r_[start,breaks.x[(breaks.x>start)&(breaks.x<end)],end])
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            width=hi-lo
            i=int(np.searchsorted(breaks.x,(lo+hi)/2,side='right'))-1
            clock=_affine(breaks.c[::-1,i],lo-breaks.x[i],width)
            slope=deriv(clock)/width
            curvature=deriv(slope)/width
            c2=np.convolve(clock,clock)
            c3=np.convolve(clock,c2)
            pos=_affine(segment['coefficients'][:,active],(lo-start)/(end-start),width/(end-start))
            v=deriv(pos)/width
            a=deriv(v)/width
            j=deriv(a)/width
            numerators=(v,_times_clock(a,clock)-_times_clock(v,slope),
                        _times_clock(j,c2)-3*_times_clock(a,np.convolve(clock,slope))+
                        _times_clock(v,3*np.convolve(slope,slope)-np.convolve(clock,curvature)))
            for num,den,cap in zip(numerators,(clock,c3,np.convolve(c2,c3)),caps.T):
                bound=den[:,None]*cap
                size=max(len(num),len(den))
                coeff=np.zeros((size,2*len(cap)))
                coeff[:len(den)]=np.hstack((bound,bound))
                coeff[:len(num)]+=np.hstack((-num,num))
                controls=bernstein_transform(size)@coeff
                if not np.isfinite(controls).all():return False
                margin=np.maximum(1.,np.max(np.abs(controls),axis=0))*1e-10
                for k in np.flatnonzero(np.min(controls,axis=0)<margin):
                    if not nonnegative(Polynomial(coeff[:,k])):return False
    return True


def fit(segments, limits_by_joint, speed=1., jaw=False, refine=False):
    """Choose a speed profile on the existing path, or keep the previous timing."""
    durations = np.array([seg['seconds'] for seg in segments])
    edges = np.r_[0., np.cumsum(durations)]
    length = edges[-1]
    if length < .45:
        return None
    moving = np.any(np.array([s['coefficients'][1:] for s in segments]) != 0., axis=(0,1))
    if not moving.any():
        return None
    caps = limits_by_joint[moving]
    size = min(30, max(11, int(length*4)+6)) if refine else min(17, max(7, int(length*2.3)+4))
    knots = np.r_[np.repeat(0.,4), np.linspace(0.,length,size-2)[1:-1], np.repeat(length,4)]
    basis = BSpline(knots, np.eye(size), 3)
    # Both sides of a waypoint are included, since its jerk can change.
    samples = np.concatenate([np.linspace(lo,hi,26) for lo,hi in zip(edges[:-1], edges[1:])])
    design = [basis.derivative(n)(samples) for n in (0,1,2)]
    source_derivatives = []
    progress = np.linspace(0.,1.,26)
    for order in (1,2,3):
        derivative = [np.polynomial.polynomial.polyval(progress,
            np.polynomial.polynomial.polyder(seg['coefficients'][:,moving], order)).T/sec**order
            for seg,sec in zip(segments,durations)]
        source_derivatives.append(np.concatenate(derivative))
    q1,q2,q3 = source_derivatives
    integral = basis.antiderivative()
    per_segment = np.diff(integral(edges),axis=0)
    weights = per_segment.sum(axis=0)

    def feasible(scales):
        rate,slope,curvature = ((matrix @ scales)[:,None] for matrix in design)
        speed = q1/rate
        accel = q2/rate**2 - q1*slope/rate**3
        jerk = q3/rate**3 - 3*q2*slope/rate**4 + q1*(3*slope**2/rate**5-curvature/rate**4)
        derivatives = np.stack((speed,accel,jerk),axis=-1)
        # Keep the tightest joint constraint for each sample and derivative.
        # Check the complete curve of every moving joint again in certify().
        ratios = np.max(np.abs(derivatives / (.975*caps)), axis=1)
        return np.r_[1.-ratios.ravel(), per_segment @ scales - .2005]

    def slope_bounds(scales):
        # Analytical Jacobian of the clock inequalities for SLSQP.
        rate,slope,curvature = ((matrix @ scales)[:,None] for matrix in design)
        u = 1./rate
        v = q1*u
        a = q2*u**2 - q1*slope*u**3
        j = q3*u**3 - (3*q2*slope+q1*curvature)*u**4 + 3*q1*slope**2*u**5
        def rows(k, val, dr, ds=0., dc=0.):
            row = np.arange(len(val))
            joint = np.argmax(abs(val)/caps[:,k], axis=1)
            grad = dr[row,joint,None]*design[0]
            if k: grad += ds[row,joint,None]*design[1]
            if k==2: grad += dc[row,joint,None]*design[2]
            return grad*(-np.sign(val[row,joint])/(.975*caps[joint,k]))[:,None]
        dv = rows(0,v,-v*u)
        da = rows(1,a,-2*a*u+q1*slope*u**4,-q1*u**3)
        dj = rows(2,j,-3*j*u+(3*q2*slope+q1*curvature)*u**5-6*q1*slope**2*u**6,
                  -3*q2*u**4+6*q1*slope*u**5,-q1*u**4)
        return np.vstack((np.stack((dv,da,dj),axis=1).reshape(-1,size),per_segment))

    bounds = [(.12,1.75) if refine else (.22,1.32)]*size
    guess = np.full(size,1.02)
    # A nonzero tangent at an unretimed boundary must retain its original
    # velocity and acceleration. An open cubic spline fixes the rate and its
    # slope there when the two end coefficients are both one.
    if any(abs(v)>1e-9 for v in segments[0]['v0'].values()):
        bounds[:2] = [(1.,1.)]*2
        guess[:2] = 1.
    if any(abs(v)>1e-9 for v in segments[-1]['v1'].values()):
        bounds[-2:] = [(1.,1.)]*2
        guess[-2:] = 1.
    if jaw:
        # Gain time in mid-stroke while preserving a gradual approach to contact.
        bounds[-3:] = [(1.,1.32)]*3
    result = minimize(lambda x: weights @ x, guess, jac=lambda _: weights,
                      method='SLSQP', bounds=bounds,
                      constraints=[dict(type='ineq',fun=feasible,jac=slope_bounds)],
                      options=dict(maxiter=50,ftol=1e-7))
    scales = result.x
    if (not np.isfinite(scales).all() or np.min(feasible(scales)) < -1e-5 or
            weights @ scales >= length-.025):
        return None
    # Grid optimization can miss a narrow extremum. Back off toward the
    # validated original clock, keeping any fixed endpoint coefficients at one.
    for blend in ((0., .08, .18, .33) if jaw else (0., .012, .04, .08, .18, .33)):
        slower = scales+blend*(1.-scales)
        if weights @ slower >= length-.025:
            break
        rate = BSpline(knots, slower, 3)
        if certify(rate, segments, edges, caps, moving):
            # Uniformly slow the certified clock, never change the geometric path.
            if speed != 1.:
                rate = BSpline(knots, slower/speed, 3)
            integral = rate.antiderivative()
            return [PathTime(rate,integral,lo,hi) for lo,hi in zip(edges[:-1],edges[1:])]
    return None


def transfer_limits(arm, budget, limit_scale):
    from .grasp_speed import motion_budget, ARM_ACCEL, WAIST_ACCEL
    from control_center_joint_control.joint_definitions import JOINT_TO_GROUP
    caps = np.asarray([limits(n) for n in ALL_JOINTS])*limit_scale
    if not budget:
        return caps, 1.
    # Fit at the common pick speed first, then apply the slider to the entire
    # arm/waist clock. Lower machine limits must also survive a failed fit.
    budget = motion_budget(budget)
    v_arm = budget['vendor_grasp_arm_speed_deg_s']
    v_waist = budget['vendor_grasp_waist_speed_deg_s']
    speed = budget['grasp_speed_percent']/100. * min(1., v_arm/60., v_waist/20.)
    for j,name in enumerate(ALL_JOINTS):
        if JOINT_TO_GROUP[name] == arm+'_arm':
            velocity, accel = 60., ARM_ACCEL
        elif name in ('Joint_Waist_Pitch','Joint_Waist_Yaw'):
            velocity, accel = 20., WAIST_ACCEL
        else:
            continue
        # Limit acceleration changes over at least 0.2 s on a transfer.
        caps[j] = velocity, accel, accel/.20
    return caps, speed


def retime(staged, segments, phases, limit_scale, record):
    """Time through moves as blocks; keep stationary jaw events separate."""
    limits_by_joint, speed = transfer_limits(record["transfer_arm"], record.get("transfer_budget"), limit_scale)
    if record.get('transfer_budget'):
        for s in segments:
            s['transfer_owner'] = record['transfer_arm']
    keyframes = staged['keyframes']
    first = 0
    for index, (frame,phase) in enumerate(zip(keyframes,phases)):
        jaw = phase[1] != '关节到位并停稳'
        next_body = index+1<len(phases) and phases[index+1][1]=='关节到位并停稳'
        if not jaw and next_body and frame['hold_sec']==0.:
            continue
        end = index+1
        section = segments[first:end]
        pace = 1. if jaw else speed
        if jaw and (not record.get('transfer_budget') or section[0]['seconds'] < 1.):
            first = end
            continue
        # Keep the existing certified clock unless finer timing saves time
        # on the very same path. Jaw events retain their original schedule.
        clocks = None
        duration = sum(s['seconds'] for s in section)/pace
        for refine in ((False, True) if not jaw and record.get('transfer_budget') else (False,)):
            try:
                candidate = fit(section,limits_by_joint,pace,jaw,refine)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if candidate and (seconds := sum(c.duration for c in candidate)) < duration:
                clocks, duration = candidate, seconds
        for i,segment in enumerate(section):
            if clocks:
                segment['path_time'] = clocks[i]
                segment['seconds'] = clocks[i].duration
            else:
                segment['seconds'] /= pace
            keyframes[first+i]['transition_sec'] = segment['seconds']
        first = end
