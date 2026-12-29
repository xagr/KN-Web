export type SceneKind = 'single' | 'binary' | 'multiple';

export interface Hole {
  x: number;
  y: number;
  z: number;
  mass: number; // multiple of the reference mass, radius in reference Rs
  spin: number;
  charge: number;
}

export const DEFAULT_HOLES: readonly Hole[] = Object.freeze([
  { x:-7, y:0, z:0, mass:1, spin:0.3, charge:0 },
  { x:7, y:0, z:0, mass:1, spin:-0.3, charge:0 },
  { x:0, y:7, z:-6, mass:0.75, spin:0.8, charge:0.2 },
  { x:0, y:-7, z:6, mass:0.75, spin:0, charge:0 },
].map(hole => Object.freeze(hole)));

export function editHole(hole: Hole, key: keyof Hole, value: number): Hole {
  if (!Number.isFinite(Math.fround(value)) || (key === 'mass' && Math.fround(value) <= 0)) return hole;
  return { ...hole, [key]:value };
}

// Header followed by four pairs of vec4. The binary worldline uses total
// geometric mass M=1, equal to the Schwarzschild radius of either initial hole.
export function packSystem(holes: readonly Hole[], count: number, binary: boolean, time: number): Float32Array<ArrayBuffer> {
  const data = new Float32Array(36);
  if (binary) {
    data.set([2, time, 1600, 1]);
    return data;
  }
  let radius = 0, mass = 0;
  for (let i=0; i<count; i++) {
    const h = holes[i], m = 0.5*h.mass;
    radius = Math.max(radius,Math.hypot(h.x,h.y,h.z)+501*h.mass);
    mass += m;
    data.set([h.x,h.y,h.z,m,0,h.spin*m,0,(h.charge*m)**2],4+8*i);
  }
  data.set([count,0,radius,mass]);
  return data;
}
