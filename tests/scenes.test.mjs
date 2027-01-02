import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Camera } from '../src/camera/camera.ts';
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
