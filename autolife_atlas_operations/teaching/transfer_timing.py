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


def certify(rate, segments, edges, caps, active):
    """Check velocity, acceleration and jerk on each smooth polynomial piece."""
    breaks = PPoly.from_spline(rate)
    for segment, start, end in zip(segments, edges[:-1], edges[1:]):
        cuts = np.unique(np.r_[start, breaks.x[(breaks.x > start) & (breaks.x < end)], end])
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            width = hi-lo
            piece = int(np.searchsorted(breaks.x, (lo+hi)/2, side='right'))-1
            clock = Polynomial(breaks.c[:,piece][::-1])(Polynomial([lo-breaks.x[piece], width]))
            clock_slope = clock.deriv()/width
            clock_curvature = clock_slope.deriv()/width
            clock2, clock3, clock5 = clock**2, clock**3, clock**5
            path = Polynomial([(lo-start)/(end-start), width/(end-start)])
            for coeff, cap in zip(segment['coefficients'][:,active].T, caps):
                position = Polynomial(coeff)(path)
                velocity = position.deriv()/width
                accel = velocity.deriv()/width
                jerk = accel.deriv()/width
                numerators = (velocity, accel*clock-velocity*clock_slope,
                    jerk*clock2-3*accel*clock*clock_slope+
                    velocity*(3*clock_slope**2-clock*clock_curvature))
                for num, den, maximum in zip(numerators, (clock,clock3,clock5), cap):
                    bound = den*maximum
                    if not nonnegative(bound-num) or not nonnegative(bound+num):
                        return False
    return True


def fit(segments, limits_by_joint):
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
    size = min(17, max(7, int(length*2.3)+4))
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
        return np.r_[1.-np.abs(derivatives / (.975*caps)).ravel(), per_segment @ scales - .2005]

    bounds = [(.22,1.32)]*size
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
    result = minimize(lambda x: weights @ x, guess, jac=lambda _: weights,
                      method='SLSQP', bounds=bounds,
                      constraints=[dict(type='ineq',fun=feasible)],
                      options=dict(maxiter=50,ftol=1e-7))
    scales = result.x
    if (not np.isfinite(scales).all() or np.min(feasible(scales)) < -1e-5 or
            weights @ scales >= length-.025):
        return None
    # Grid optimization can miss a narrow extremum. Back off toward the
    # validated original clock, keeping any fixed endpoint coefficients at one.
    for blend in (0., .08, .18, .33):
        slower = scales+blend*(1.-scales)
        if weights @ slower >= length-.025:
            break
        rate = BSpline(knots, slower, 3)
        if certify(rate, segments, edges, caps, moving):
            integral = rate.antiderivative()
            return [PathTime(rate,integral,lo,hi) for lo,hi in zip(edges[:-1],edges[1:])]
    return None


def retime(staged, segments, phases, limit_scale):
    """Retime only continuous body motion. Gripper and hold timings stay intact."""
    limits_by_joint = np.asarray([limits(n) for n in ALL_JOINTS])*limit_scale
    keyframes = staged['keyframes']
    first = 0
    for index, (frame,phase) in enumerate(zip(keyframes,phases)):
        if phase[1] != '关节到位并停稳':
            first = index+1
            continue
        next_body = index+1<len(phases) and phases[index+1][1]=='关节到位并停稳'
        if next_body and frame['hold_sec']==0.:
            continue
        end = index+1
        section = segments[first:end]
        try:
            clocks = fit(section,limits_by_joint)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            clocks = None
        if clocks:
            for keyframe, segment, path_time in zip(keyframes[first:end],section,clocks):
                segment['path_time'] = path_time
                segment['seconds'] = path_time.duration
                keyframe['transition_sec'] = path_time.duration
        first = end

