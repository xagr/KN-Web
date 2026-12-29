import { metricCharge, type Parameters } from '../physics/parameters.ts';
import { packSystem } from '../physics/multiple.ts';
import { UNIFORM_SIZES } from './uniform-layout.ts';
import type { UniformBuffers } from './buffers.ts';
import type { ScenePasses } from './scene-passes.ts';

// The endpoint solver needs only an outer turning point. Select RK4 for
// interior / extended rays and for passes that sample fields along the path.
export function optionalKey(p: Parameters, position?: readonly number[]): string {
  if (p.scene !== 'single') return p.scene;
  if (p.separated && position && p.debugView === 3 && !p.nativeDebug &&
      !p.maximalExtension && !p.diskEnabled && !p.jetEnabled && !p.denseStarEnabled && p.observerMode !== -1) {
    // Use the uniform precision for the extremal boundary.
    const f = Math.fround;
    const a = f(p.spin/2), q = f(metricCharge(p)/2);
    const gap = 0.25 - f(f(a*a) + (p.imaginaryCharge ? -f(q*q) : f(q*q)));
    if (gap >= 0 && Math.abs(a) <= 0.5 && Math.abs(q) <= 0.5) {
      const outer = 0.5 + Math.sqrt(gap);
      const [x,y,z] = position;
      if ((x*x+z*z)/(outer*outer+a*a) + y*y/(outer*outer) > 1) {
        const method = p.spatialGrid > 0 ? 'separated-grid' : 'separated';
        return p.imaginaryCharge ? method+'-imaginary' : method;
      }
    }
  }
  return p.imaginaryCharge ? `imaginary:${p.spatialGrid}` : '';
}

// GridPhaseRay is a count and four scalar-packed 20-byte hits. The
// composite retraces missing entries when the device binding limit is hit.
export function gridPhaseBytes(width: number, height: number, limit: number): number {
  const stride = 84;
  return stride * Math.min(Math.max(1,width*height),Math.floor(limit/stride));
}

// Each optional path is published only after both lens passes are ready.
// Ordinary single-hole frames need neither the worldline nor extra bindings.
export class OptionalScene {
  private grid?: { layout: GPUBindGroupLayout; full: UniformBuffers; half: UniformBuffers };
  private phases?: GPUBuffer;
  private system?: GPUBuffer;
  private orbit?: GPUBuffer;
  private prepass!: GPURenderPipeline;
  private composite!: GPURenderPipeline;
  private full!: GPUBindGroup;
  private half!: GPUBindGroup;
  private members?: Parameters['holes'];
  private count = 0;
  private time?: number;

  static async create(key: string, device: GPUDevice, full: UniformBuffers, half: UniformBuffers,
    background: GPUBindGroupLayout, passes: ScenePasses, source: (screen?: string) => string,
    signal: AbortSignal, baseUrl: string): Promise<OptionalScene> {
    const scene = new OptionalScene();
    try {
      const binary = key === 'binary';
      const multi = binary || key === 'multiple';
      let layout = full.layout;
      let code: string;
      let constants: Record<string,number>;
      if (multi) {
        const [shader,orbit] = await Promise.all([
          import('../shaders/multiple.wgsl?raw'),
          binary ? loadOrbit(baseUrl,signal) : new Float32Array(8),
        ]);
        signal.throwIfAborted();
        code = source(shader.default);
        constants = { ORBITING: Number(binary), MAXIMAL_EXTENSION_MODE: 0 };
        layout = device.createBindGroupLayout({ entries: [
          ...[...UNIFORM_SIZES,144].map((minBindingSize,binding) => ({
            binding, visibility: GPUShaderStage.FRAGMENT, buffer: { minBindingSize },
          })),
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        ] });
        scene.system = device.createBuffer({ size:144, usage:GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        scene.orbit = device.createBuffer({ size:orbit.byteLength, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(scene.orbit,0,orbit);
        scene.full = full.withExtras(layout,scene.system,scene.orbit);
        scene.half = half.withExtras(layout,scene.system,scene.orbit);
      } else {
        if (key.startsWith('separated')) {
          const shader = await import('../shaders/separated.wgsl?raw');
          let screen = shader.default;
          if (key.startsWith('separated-grid')) {
            const grid = await import('../shaders/separated-grid.wgsl?raw');
            screen += '\n'+grid.default;
            layout = device.createBindGroupLayout({ entries: [
              ...UNIFORM_SIZES.map((minBindingSize,binding) => ({
                binding, visibility: GPUShaderStage.FRAGMENT, buffer: { minBindingSize },
              })),
              { binding:4, visibility:GPUShaderStage.FRAGMENT, buffer:{ type:'storage' } },
            ] });
            scene.grid = { layout,full,half };
          }
          code = source(screen);
          constants = { IMAGINARY_CHARGE:Number(key.endsWith('-imaginary')),
            MAXIMAL_EXTENSION_MODE:0, DIAGNOSTICS_ENABLED:0, RADIATION_ENABLED:0 };
        } else {
          code = source();
          constants = { IMAGINARY_CHARGE:1, SPATIAL_GRID_MODE:Number(key.split(':')[1]) };
        }
        scene.full = full.bindGroup;
        scene.half = half.bindGroup;
      }
      const module = device.createShaderModule({ label:key,code });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter(m=>m.type==='error');
      if (errors.length) throw new Error(errors.map(m=>`WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
      signal.throwIfAborted();
      const configs = [
        { entryPoint:scene.grid ? 'fs_grid_prepass' : 'fs_prepass', layouts:[layout], formats:['rgba32float','rgba16float'] },
        { entryPoint:scene.grid ? 'fs_grid_composite' : 'fs_composite', layouts:[layout,background,passes.prepassLayout], formats:['rgba16float'] },
      ];
      const [prepass,composite] = await Promise.all(configs.map(config=>device.createRenderPipelineAsync({
        label: `${key} / ${config.entryPoint}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: config.layouts }),
        vertex: { module,entryPoint:'vs_main' },
        fragment: { module,entryPoint:config.entryPoint,constants,
          targets:config.formats.map(format=>({ format:format as GPUTextureFormat })) },
      })));
      signal.throwIfAborted();
      // Lens frames always use the composite, including full-resolution tracing.
      scene.prepass = prepass;
      scene.composite = composite;
      return scene;
    } catch (error) {
      scene.dispose();
      throw error;
    }
  }

  encode(device: GPUDevice, passes: ScenePasses, encoder: GPUCommandEncoder, target: GPUTextureView,
    background: GPUBindGroup, p: Parameters): void {
    if (this.grid) {
      const { layout,full,half } = this.grid;
      const [w,h] = half.data.game;
      const limit = Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize);
      const size = p.prepass ? gridPhaseBytes(Math.max(1,Math.floor(w)),Math.max(1,Math.floor(h)),limit) : 84;
      if (this.phases?.size !== size) {
        this.releasePhases();
        this.phases = device.createBuffer({ label:'Grid crossing phases',size,usage:GPUBufferUsage.STORAGE });
        this.full = full.withExtras(layout,this.phases);
        this.half = half.withExtras(layout,this.phases);
      }
    }
    if (this.system && (this.members !== p.holes || this.count !== p.holeCount || this.time !== p.binaryTime)) {
      device.queue.writeBuffer(this.system,0,packSystem(p.holes,p.holeCount,p.scene==='binary',p.binaryTime));
      this.members = p.holes;
      this.count = p.holeCount;
      this.time = p.binaryTime;
    }
    passes.encodePrepared(encoder,target,this.full,this.half,background,p.prepass,true,this.prepass,this.composite);
  }

  releasePhases(): void {
    this.phases?.destroy();
    this.phases = undefined;
  }

  dispose(): void {
    this.releasePhases();
    this.system?.destroy();
    this.orbit?.destroy();
  }
}

async function loadOrbit(base: string,signal: AbortSignal): Promise<Float32Array<ArrayBuffer>> {
  const response = await fetch(`${base}binary-orbit.bin`,{ signal });
  if (!response.ok) throw new Error(`轨道数据 HTTP ${response.status}`);
  const rows = new Float32Array(await response.arrayBuffer());
  if (!(rows[0]<0 && rows[1]>0 && rows.length===4*(Math.ceil(rows[1])-rows[0]+2)) ||
      !rows.every(Number.isFinite)) throw new Error('双洞轨道数据无效');
  return rows;
}
