import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Camera } from '../src/camera/camera.ts';
import { ObserverTrajectory, observerMetric } from '../src/physics/observer-trajectory.ts';
import { DEFAULT_PARAMETERS } from '../src/physics/parameters.ts';
import { gridPhaseBytes, horizonCompanion, needsAntiverse, optionalKey, separatedDiagnostic } from '../src/renderer/optional-scenes.ts';
import { renderSize } from '../src/renderer/render-size.ts';
import { prepassFrame, UniformData } from '../src/renderer/uniform-layout.ts';

const outside = [0, 0, 24];
const scene = (overrides, position = outside) => optionalKey({ ...DEFAULT_PARAMETERS, ...overrides }, position);

test('the horizon belongs to the transported solver, including the extremal boundary', () => {
  assert.equal(scene({ spin: 0 }, [0, 1, 0]), 'separated-transport');
  assert.equal(scene({ spin: 0 }, [0, 1.0001, 0]), 'separated');
  assert.equal(scene({ spin: 1 }, [0, 0, 0.65]), 'separated-transport');
  assert.equal(scene({ spin: 1 }, [0, 0.65, 0]), 'separated');
  assert.equal(scene({ spin: 0.8, charge: 0.6 }), 'separated');
  assert.equal(scene({ spin: 0.8, magneticCharge: 0.61 }), 'separated-transport');
  assert.equal(scene({ spin: 0.8, magneticCharge: 0.61, imaginaryCharge: true }), 'separated-imaginary');
});

test('grid and charge select matching pipelines on both sides of the horizon', () => {
  for (const spatialGrid of [-1, 0, 1, 2]) {
    for (const imaginaryCharge of [false, true]) {
      const p = { ...DEFAULT_PARAMETERS, spatialGrid, imaginaryCharge };
      const suffix = imaginaryCharge ? '-imaginary' : '';
      const exterior = (spatialGrid > 0 ? 'separated-grid' : 'separated') + suffix;
      const interior = 'separated-transport' + suffix;
      assert.equal(scene(p), exterior);
      assert.equal(scene(p, [0, 0.2, 0.2]), interior);
      assert.equal(horizonCompanion(p, exterior), interior);
      assert.equal(horizonCompanion(p, interior), exterior);
      for (const mode of [{ maximalExtension: true }, { observerMode: -1 }]) {
        assert.equal(scene({ ...p, ...mode }), interior);
        assert.equal(horizonCompanion({ ...p, ...mode }, interior), '');
      }
    }
  }
});

test('media combinations respect diagnostics, RK4 and multi-hole overrides', () => {
  for (let mask = 1; mask <= 7; mask++) {
    const p = { diskEnabled: !!(mask & 1), jetEnabled: !!(mask & 2), denseStarEnabled: !!(mask & 4) };
    const key = 'separated-media-' + mask;
    assert.equal(scene(p), key);
    assert.equal(scene({ ...p, spatialGrid: 2, maximalExtension: true }), key);
    assert.equal(scene({ ...p, imaginaryCharge: true }), key + '-imaginary');
    assert.equal(scene({ ...p, specializeRadiation: false }), 'separated-media-7');
    assert.equal(horizonCompanion({ ...DEFAULT_PARAMETERS, ...p }, key), '');
  }
  const disk = { diskEnabled: true };
  assert.equal(scene({ ...disk, nativeDebug: 5 }), 'separated-media-debug');
  assert.equal(scene({ ...disk, debugView: 4 }), 'separated-media-debug');
  assert.equal(scene({ ...disk, separated: false }), '');
  assert.equal(scene({ ...disk, separated: false, imaginaryCharge: true, spatialGrid: 2 }), 'imaginary:2');
  for (const kind of ['binary', 'multiple']) assert.equal(scene({ ...disk, scene: kind }), kind);
});

test('step and magnification diagnostics use the frame uniforms in every solver', () => {
  const frame = { width: 641, height: 361, time: 0, deltaTime: 0 };
  const camera = new Camera().basis();
  const data = new UniformData();
  for (const [solver, key] of [
    [{}, 'separated-media-debug'],
    [{ imaginaryCharge: true }, 'separated-media-debug-imaginary'],
    [{ separated: false }, ''],
    [{ scene: 'binary' }, 'binary'],
    [{ scene: 'multiple' }, 'multiple'],
  ]) {
    for (const [view, mode] of [[{ nativeDebug: 3 }, 3], [{ nativeDebug: 6 }, 6], [{ debugView: 4 }, 3]]) {
      const p = { ...DEFAULT_PARAMETERS, ...solver, ...view };
      assert.equal(scene(p), key);
      const separated = key.startsWith('separated');
      assert.equal(separatedDiagnostic(key), separated);
      const full = { ...frame, prepass: p.prepass && !separatedDiagnostic(key) };
      for (const size of [full, prepassFrame(full)]) {
        data.update(size, p, camera);
        assert.equal(data.blackHole[7], Number(separated));
        assert.equal(data.blackHole[10], mode);
      }
      assert.equal(p.prepass, true);
    }
  }
});

test('only request the opposite sky when the signed ray can reach it', () => {
  const naked = { ...DEFAULT_PARAMETERS, spin: 1.1 };
  const kerr = { ...DEFAULT_PARAMETERS, spin: 0.8 };
  assert.equal(needsAntiverse(naked, outside), true);
  assert.equal(needsAntiverse(kerr, outside), false);
  assert.equal(needsAntiverse(kerr, [0, 0.1, 0]), true);
  for (const extra of [{ separated: false }, { maximalExtension: true }, { background: 'grid' }, { scene: 'binary' }]) {
    assert.equal(needsAntiverse({ ...naked, ...extra }, outside), false);
  }
});

test('half-size textures round down while projection keeps fractional pixels', () => {
  for (const [width, height, half] of [[257, 145, [128, 72]], [1, 1, [1, 1]], [1, 145, [1, 72]]]) {
    assert.deepEqual(renderSize(width, height, 8192).half, half);
    const frame = prepassFrame({ width, height, time: 0, deltaTime: 0, jitter: [-0.25, 0.125] });
    assert.deepEqual([frame.width, frame.height, frame.jitter], [width / 2, height / 2, [-0.125, 0.0625]]);
  }
  assert.deepEqual(renderSize(8192, 4096, 2048), { full: [2048, 1024], half: [1024, 512] });
});

test('the phase cache fits whole records within the device limit', () => {
  const limit = 128 * 1024 * 1024;
  for (const capacity of [4, 8]) {
    const stride = 4 + 20 * capacity;
    assert.equal(gridPhaseBytes(1920, 1080, limit, capacity), limit - limit % stride);
    assert.equal(gridPhaseBytes(300.5, 200.5, limit, capacity), 300 * 200 * stride);
  }
  assert.equal(gridPhaseBytes(0.5, 0.5, limit), 84);
});

test('binary orbit starts with equal masses at ±8 and ends in one remnant', () => {
  const bytes = readFileSync(new URL('../public/binary-orbit.bin', import.meta.url));
  const orbit = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const [start, end, mass, spin] = orbit;
  assert.equal(orbit.length, 4 * (Math.ceil(end) - start + 2));
  assert.ok(orbit.every(Number.isFinite));
  assert.ok(end > 179 && end < 180 && mass > 0 && mass < 1 && spin > 0 && spin < mass);
  const atZero = (1 - start) * 4;
  assert.deepEqual([...orbit.slice(atZero, atZero + 2)], [-8, 0]);
  assert.ok(orbit[atZero + 3] > 0);
  assert.deepEqual([...orbit.slice(-4)], [0, 0, 0, 0]);
});

const lensBasis = { position: [0, 0, 40], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1] };
const lensFrame = { width: 257, height: 145, time: 0, deltaTime: 0 };

test('ordinary lenses classify the observer in the local metric and retain the null limit', () => {
  const data = new UniformData();
  const project = (position, options) => data.update(lensFrame,
    { ...DEFAULT_PARAMETERS, spin: 0, manualVelocity: true, ...options }, { ...lensBasis, position });
  project([0, 0, 0.96], { spin: 0.95 });
  assert.ok(data.spacelike && data.opticalScale > 0);
  project(outside, { observerMode: 2, velocityZ: -1.5 });
  assert.ok(data.spacelike && data.sheetCoefficient < 0);
  const forward = data.camera.slice(52);
  project(outside, { observerMode: 3, velocityZ: 1.5 });
  assert.ok(forward.every((v, i) => data.camera[52 + i] === v));
  project([0, 24, 0], { observerMode: 2, velocityX: 1.5 });
  assert.ok(data.spacelike && data.sheetCoefficient === 0);
  project([0, 0, 1000], { observerMode: 2, velocityX: 1 });
  assert.equal(data.opticalScale, 0);
  project([0, 0, 1000], { observerMode: 2, velocityX: 1, velocityY: 1e-4 });
  assert.ok(data.spacelike && Math.abs(data.opticalScale - 1e-4) < 1e-10);
});

test('G retains a 1.2c initial velocity and changing optical sheets preserves the KS event', () => {
  const t = new ObserverTrajectory();
  t.initialize(lensBasis.position, [1.2, 0, 0], 0, 0);
  const { position, U } = t.frame(lensBasis);
  const g = observerMetric(position, 0, 0).down;
  const norm = U.reduce((sum, a, i) => sum + a * g[i].reduce((s, b, j) => s + b * U[j], 0), 0);
  assert.ok(Math.abs(norm - 1) < 1e-12);
  assert.equal(Math.fround(U[0] / U[3]), Math.fround(1.2));
  const data = new UniformData();
  const p = { ...DEFAULT_PARAMETERS, observerMode: -1, spin: 0, maximalExtension: true };
  t.lookSpacelike(Math.PI / 2, 0);
  assert.ok(t.onSeam);
  assert.equal(t.setSpacelikeMode(1), false);
  t.resetSpacelikeView(-1);
  assert.ok(t.setSpacelikeMode(1));
  const frame = { ...lensFrame, jitter: [0.25, -0.125], tetrad: t.frame(lensBasis) };
  data.update(frame, p, lensBasis);
  assert.ok(data.spacelike && data.sheetCoefficient < 0);
  assert.equal(data.blackHole[13], 1);
  assert.deepEqual([...data.camera.slice(0, 4)], position);

  const copied = new UniformData(), independent = new UniformData();
  copied.copyForPrepass(data, prepassFrame(frame));
  independent.update(prepassFrame(frame), p, lensBasis);
  assert.deepEqual(copied.expectedReadback(), independent.expectedReadback());
});

test('crossing the light cone twice at paused simulation time holds the event and central ray', () => {
  const t = new ObserverTrajectory();
  t.initialize([0, 0, 90], [0.99, 0, 0], 0, 0);
  const event = t.state.slice(0, 4);
  const ray = t.lookRay(lensBasis);
  for (const sign of [1, -1]) {
    assert.ok(t.startCausalBridge(0, 0, lensBasis));
    t.advance(0.5, 0, DEFAULT_PARAMETERS.massSolar, 0, 0);
    assert.equal(t.currentCausalSign, 0);
    assert.equal(t.frame(lensBasis).projection[2], 0);
    t.advance(0.5, 0, DEFAULT_PARAMETERS.massSolar, 0, 0);
    assert.equal(t.causalSign, sign);
    assert.equal(t.properTime, 0);
    assert.deepEqual(t.state.slice(0, 4), event);
    assert.ok(t.lookRay(lensBasis).every((v, i) => Math.abs(v - ray[i]) < 1e-10));
  }
});

test('extremal G camera preserves the subpixel horizon offset for the separated ray frame', () => {
  const data = new UniformData();
  const t = new ObserverTrajectory();
  const p = { ...DEFAULT_PARAMETERS, observerMode: -1, spin: 1, maximalExtension: true };
  for (const side of [-1, 1]) {
    t.initialize([0, 0, Math.SQRT1_2 + side * 1e-7], [0.711, 0, 0], 0.5, 0);
    const tetrad = t.frame(lensBasis);
    data.update({ ...lensFrame, tetrad, separated: true }, p, lensBasis);
    assert.equal(data.camera[55], 3);
    assert.equal(Math.sign(data.camera[87]), side);
    assert.ok(data.camera.every(Number.isFinite));
    assert.ok(data.camera.slice(60, 80).some(v => v !== 0));
    data.update({ ...lensFrame, tetrad, separated: false }, p, lensBasis);
    assert.equal(data.camera[55], 1);
    assert.ok(data.camera.slice(60, 80).every(v => v === 0));
  }
});
