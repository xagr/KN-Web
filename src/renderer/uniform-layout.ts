import { packObserverLens } from '../physics/observer-lens.ts';
import type { CameraBasis } from '../camera/camera.ts';
import type { TetradFrame } from '../physics/observer-trajectory.ts';
import { radiusLightYears } from './temporal.ts';
import { diagnosticMode, metricCharge, type Parameters } from '../physics/parameters.ts';

// Byte sizes and float-word offsets are documented in docs/uniform-layout.md.
export const UNIFORM_SIZES = [32, 64, 352, 128] as const;

export interface FrameData {
  width: number;
  height: number;
  time: number;
  deltaTime: number;
  simulationTime?: number; // original GameTime, seconds scaled by TimeRate
  tetrad?: TetradFrame;
  separated?: boolean; // actual pipeline, including a temporary RK4 fallback
  cameraVelocity?: readonly [number,number,number];
  jitter?: readonly [number, number];
  postProcessing?: boolean;
  prepass?: boolean;
}

// NPGS allocates floor(full/2), clamped to 1, but passes full*0.5 as
// Resolution. Do not substitute the integer attachment size, even at 1x1.
export function prepassFrame(frame: FrameData): FrameData {
  return { ...frame, width: frame.width * 0.5, height: frame.height * 0.5,
    jitter: [0.5 * (frame.jitter?.[0] ?? 0), 0.5 * (frame.jitter?.[1] ?? 0)] };
}

export class UniformData {
  readonly game = new Float32Array(8);
  readonly gameIntegers = new Uint32Array(this.game.buffer);
  readonly blackHole = new Float32Array(16);
  readonly emission = new Float32Array(32);
  readonly camera = new Float32Array(UNIFORM_SIZES[2]/4);

  get spacelike() { return this.camera[52] > 0.5; }
  get opticalScale() { return this.camera[54]; }
  get sheetCoefficient() { return this.blackHole[3] === -1 ? -this.camera[36] : this.camera[53]; }

  update(frame: FrameData, parameters: Parameters, camera: CameraBasis): void {
    this.game.set([frame.width, frame.height, parameters.fovDegrees * Math.PI / 180, frame.time,
      frame.deltaTime, parameters.quality, 0, Number(frame.postProcessing ?? false)]);
    this.gameIntegers[6] = parameters.debugView;
    const single = parameters.scene === 'single';
    const extended = single && parameters.maximalExtension;
    const sheet = frame.tetrad?.sign;
    const universeSign = sheet === undefined ? parameters.universeSign : parameters.massSolar < 0 ? -sheet : sheet;
    this.blackHole.set([parameters.massSolar, parameters.spin, metricCharge(parameters), single ? parameters.observerMode : 0,
      Number(parameters.frequencyShift), parameters.backShiftMax, parameters.backgroundBrightness, Number(!(frame.prepass ?? parameters.prepass)), parameters.spatialGrid,
      frame.tetrad?.position[3] ?? (frame.simulationTime ?? frame.time)*299792458/radiusLightYears(parameters.massSolar)/9460730472580800, diagnosticMode(parameters), 0,
      Number(extended), extended ? universeSign : 1,
      extended ? parameters.universeIndex : 0, 0]);
    this.emission.set([
      parameters.diskInnerRadius, parameters.diskOuterRadius, parameters.diskThickness, parameters.diskHopper,
      parameters.matterMu, parameters.accretionRate, parameters.diskBrightness, parameters.diskOpacity,
      parameters.reddening, parameters.diskSaturation, parameters.blackbodyIntensityExponent, parameters.redshiftColorExponent,
      parameters.redshiftIntensityExponent, parameters.photonRingBoost, parameters.photonRingTemperatureBoost, parameters.boostRotation,
      parameters.jetRedshiftIntensityExponent, parameters.jetBrightness, parameters.jetSaturation, parameters.jetShiftMax,
      Number(parameters.diskEnabled), Number(parameters.jetEnabled), 0, 0,
      parameters.denseStarRadius, parameters.denseStarBlackbodyIntensityExponent,
      parameters.denseStarRedshiftColorExponent, parameters.denseStarRedshiftIntensityExponent,
      parameters.denseStarBrightness, Number(parameters.denseStarEnabled), 0, 0,
    ]);
    this.camera.fill(0);
    this.camera.set([...camera.position, 0, ...camera.forward, 0, ...camera.right, frame.jitter?.[0] ?? 0, ...camera.up, frame.jitter?.[1] ?? 0]);
    this.camera.set([...(parameters.manualVelocity ? [parameters.velocityX,parameters.velocityY,parameters.velocityZ] : frame.cameraVelocity ?? [0,0,0]),0],16);
    if (single && frame.tetrad) {
      const t = frame.tetrad;
      this.camera.set(t.position,0);
      this.camera.set([0,0,0,Number(t.outgoing)],16);
      this.camera.set([...t.U,...t.e1,...t.e2,...t.e3],20);
    }
    if (single) {
      const q2 = (parameters.imaginaryCharge ? -1 : 1)*(parameters.charge**2+parameters.magneticCharge**2)/4;
      packObserverLens(this.camera,parameters,camera,frame.tetrad,q2,frame.separated ?? parameters.separated);
    }
  }

  // The prepass sees exactly the same event, metric and optical frame.
  // Only the resolution and pixel jitter change. Preserve the u32 debug word.
  copyForPrepass(full: UniformData, half: FrameData): void {
    this.gameIntegers.set(full.gameIntegers);
    this.game[0] = half.width;
    this.game[1] = half.height;
    this.blackHole.set(full.blackHole);
    this.camera.set(full.camera);
    this.camera[11] = half.jitter?.[0] ?? 0;
    this.camera[15] = half.jitter?.[1] ?? 0;
    this.emission.set(full.emission);
  }

  // Semantic values read by the verification shader, including u32 -> f32.
  expectedReadback(): Float32Array {
    const expected = new Float32Array([...this.game, ...this.blackHole, ...this.camera, ...this.emission]);
    expected[6] = this.gameIntegers[6];
    return expected;
  }
}
