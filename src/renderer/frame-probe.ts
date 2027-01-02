import type { UniformData } from './uniform-layout.ts';

// Opt-in only. One probe belongs to exactly one submission. The frame loop
// discards its completion after pause, disposal or device loss.
export interface FrameProbe {
  encoding(): void;
  pass(name: string, pipeline: string): GPURenderPassTimestampWrites | undefined;
  resolve(encoder: GPUCommandEncoder): void;
  submitted(key: string, prepass: [number,number] | null, full: UniformData, half: UniformData, weight: number | null): (completed: number) => void;
}

export interface FrameCapture {
  fixedClock?: { elapsed: number; simulation: number; delta: number };
  gpuTimestamps: boolean;
  begin(start: number, device: GPUDevice): FrameProbe | undefined;
}
