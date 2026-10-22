import type { Parameters } from '../physics/parameters.ts';

// Bits describe allowed shader modules. Uniforms still control visibility and
// physical parameters; 7 keeps the original dynamic path.
export function radiationMask(p: Pick<Parameters, 'diskEnabled' | 'jetEnabled' | 'denseStarEnabled'>): number {
  return Number(p.diskEnabled) | (Number(p.jetEnabled) << 1) | (Number(p.denseStarEnabled) << 2);
}

export function radiationVariant(mask: number, dynamicExtension: boolean, enabled: boolean): number {
  // Star variants changed boundary statuses; disk variants showed no measured
  // gain (disk-only also changed critical-ray colors). Keep those references.
  // Diagnostics / extension retain their independently validated pipelines.
  return enabled && !dynamicExtension && mask === 2 ? mask : 7;
}
