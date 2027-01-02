import type { CameraBasis } from '../camera/camera.ts';
import type { Parameters } from '../physics/parameters.ts';
import type { ObserverTrajectory, TetradFrame } from '../physics/observer-trajectory.ts';
import { TemporalState } from './temporal.ts';

// Application.cpp: ordinary camera -> velocity / TAA -> trajectory integration
// -> transported uniforms / zero velocity -> LastCameraWorldPos. Both the
// renderer and the host-sequence oracle use this production entry point.
export function advanceObserverFrame(
  temporal: TemporalState, camera: CameraBasis, parameters: Parameters,
  dt: number, taaEnabled: boolean, trajectory?: ObserverTrajectory,
): { weight: number; jitter: [number,number] } {
  const p = parameters;
  // Manual velocity initializes the trajectory; it must not replace the native
  // camera velocity in every subsequent four-dimensional TAA evaluation.
  const velocity = p.manualVelocity && !trajectory
    ? [p.velocityX,p.velocityY,p.velocityZ] as [number,number,number] : undefined;
  const frame = temporal.next(camera,p.massSolar,p.timeRate,dt,taaEnabled,velocity);
  if (trajectory) {
    trajectory.charge = Math.fround(p.observerCharge);
    trajectory.advance(dt,p.timeRate,p.massSolar,p.spin*.5,p.charge*.5);
    temporal.finishTrajectory(trajectory.state,p.massSolar);
  }
  return frame;
}

// A compact lens can turn, cross a sheet boundary or traverse a causal
// bridge while the free camera orientation and transported event stay fixed.
export function lensChanged(previous?: TetradFrame, current?: TetradFrame): boolean {
  if (!current || !previous) return current !== previous;
  const differs = (a?: number[], b?: number[]) => !a || !b ? a !== b
    : a.some((v,i) => Math.fround(v) !== Math.fround(b[i]));
  return current.sign !== previous.sign || current.outgoing !== previous.outgoing ||
    differs(current.view,previous.view) || differs(current.projection,previous.projection) ||
    differs(current.boostAxis,previous.boostAxis);
}

export function trajectoryReadout(t: ObserverTrajectory, p: Parameters) {
  const { speed, hasStaticObserver } = t.localMotion(p.spin*.5,p.charge*.5);
  return {
    speed, hasStaticObserver, stopped: t.stopped, path: t.properTime,
    past: t.isPastDirected, space: t.usesSpacelikeView, view: t.spacelikeMode, sheet: t.spacelikeChart,
    viewLimit: t.viewLimit, seam: t.onSeam, toSpace: t.causalSign < 0,
    canBridge: !t.bridgeActive && t.inBridgeBand(speed),
    progress: t.bridgeActive ? t.bridgeElapsed : null,
  };
}

export type TrajectoryReadout = ReturnType<typeof trajectoryReadout>;
