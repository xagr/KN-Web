import { MediaBatch } from './media-batch.ts';
import { SparseTrace } from './sparse.ts';
import { diagnosticMode, metricCharge, type Parameters } from '../physics/parameters.ts';
import { radiationMask } from './radiation-variants.ts';
import { packSystem } from '../physics/multiple.ts';
import { UNIFORM_SIZES } from './uniform-layout.ts';
import type { UniformBuffers } from './buffers.ts';
import { MEDIA_GROUP_SIZE, type MediaPrepass, type ScenePasses } from './scene-passes.ts';

function horizonParameters(p: Parameters) {
  // Use the uniform precision for the extremal boundary.
  const f = Math.fround;
  const a = f(p.spin/2), q = f(metricCharge(p)/2);
  const gap = 0.25 - f(f(a*a) + (p.imaginaryCharge ? -f(q*q) : f(q*q)));
  return { a,q,gap };
}

// Without maximal extension only a rotating naked solution, or an observer
// already inside the inner horizon, can see the opposite side of the disk.
export function needsAntiverse(p: Parameters, position: readonly number[]) {
  if (p.scene !== 'single' || !p.separated || p.maximalExtension || p.background !== 'sky' ||
      (p.debugView !== 3 && p.debugView !== 4)) return false;
  const { a,gap } = horizonParameters(p);
  if (a === 0) return false;
  if (gap < 0) return true;
  const inner = 0.5-Math.sqrt(gap);
  const [x,y,z] = position;
  return inner > 0 && (x*x+z*z)/(inner*inner+a*a)+y*y/(inner*inner) <= 1;
}

function separatedKey(p: Parameters, transport: boolean): string {
  const method = transport ? 'separated-transport' : p.spatialGrid > 0 ? 'separated-grid' : 'separated';
  return p.imaginaryCharge ? method+'-imaginary' : method;
}

// Precompile the other side of the horizon with the selected pipeline.
// Extended and transported cameras already use one pipeline on both sides.
export function horizonCompanion(p: Parameters, key: string): string {
  if (!key.startsWith('separated') || key.startsWith('separated-media') || p.maximalExtension || p.observerMode === -1) return '';
  return separatedKey(p,!key.startsWith('separated-transport'));
}

// Keep the smaller exterior pipelines for ordinary sky and grid frames.
// The general solver plans both radial branches and supports transported frames.
export function optionalKey(p: Parameters, position?: readonly number[]): string {
  if (p.scene !== 'single') return p.scene;
  if (p.separated && position && (p.debugView === 3 || p.debugView === 4)) {
    // A single signed-r solver covers both sides of the horizon. Only compile
    // material combinations actually requested, with one dynamic diagnostic path.
    const mask = radiationMask(p);
    const diagnostic = diagnosticMode(p) !== 0;
    if (mask || diagnostic) {
      const variant = diagnostic ? 'debug' : p.specializeRadiation ? mask : 7;
      return `separated-media-${variant}${p.imaginaryCharge ? '-imaginary' : ''}`;
    }
    const { a,q,gap } = horizonParameters(p);
    if (!p.maximalExtension && p.observerMode !== -1 && gap >= 0 && Math.abs(a) <= 0.5 && Math.abs(q) <= 0.5) {
      const outer = 0.5 + Math.sqrt(gap);
      const [x,y,z] = position;
      if ((x*x+z*z)/(outer*outer+a*a) + y*y/(outer*outer) > 1) {
        return separatedKey(p,false);
      }
    }
    return separatedKey(p,true);
  }
  return hamiltonKey(p);
}

export function hamiltonKey(p: Parameters): string {
  return p.imaginaryCharge ? `imaginary:${p.spatialGrid}` : '';
}

// GridPhaseRay is a count and capacity scalar-packed 20-byte hits. The
// composite retraces missing entries when the device binding limit is hit.
export function gridPhaseBytes(width: number, height: number, limit: number, capacity = 4): number {
  const stride = 4+20*capacity;
  const pixels = Math.max(1,Math.floor(width))*Math.max(1,Math.floor(height));
  return stride * Math.min(pixels,Math.floor(limit/stride));
}

// As in RecordWorldScene, diagnostics need the ray at each actual pixel.
// Keep the user's prepass preference for ordinary frames and RK4 fallback.
export function separatedDiagnostic(key: string): boolean {
  return key.startsWith('separated-media-debug');
}

// Each optional path is published only after its required passes are ready.
// Ordinary single-hole frames need neither the worldline nor extra bindings.
export class OptionalScene {
  private grid?: { noise: GPUBindingResource[]; capacity: number; layout: GPUBindGroupLayout; full: UniformBuffers; half: UniformBuffers };
  private phases?: GPUBuffer;
  private system?: GPUBuffer;
  private orbit?: GPUBuffer;
  private compute?: MediaPrepass;
  private computeWarning = '';

  prepassWarning(p: Parameters): string {
    return p.prepass && p.spatialGrid <= 0 ? this.computeWarning : '';
  }

  private prepass?: GPURenderPipeline;
  private composite!: GPURenderPipeline;
  private full!: GPUBindGroup;
  private half!: GPUBindGroup;
  private members?: Parameters['holes'];
  private count = 0;
  private time?: number;

  static async create(key: string, device: GPUDevice, full: UniformBuffers, half: UniformBuffers,
    background: GPUBindGroupLayout, passes: ScenePasses, source: (screen?: string, noiseLut?: boolean) => string,
    signal: AbortSignal, baseUrl: string): Promise<OptionalScene> {
    const scene = new OptionalScene();
    try {
      const computeMedia = key === 'separated-media-1' || key === 'separated-media-3';
      const debug = separatedDiagnostic(key);
      const binary = key === 'binary';
      const multi = binary || key === 'multiple';
      let layout = full.layout;
      let code: string;
      let batchSource = '';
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
        scene.full = full.withExtras(layout,{buffer:scene.system},{buffer:scene.orbit});
        scene.half = half.withExtras(layout,{buffer:scene.system},{buffer:scene.orbit});
      } else {
        if (key.startsWith('separated')) {
          const [pair,shader] = await Promise.all([
            import('../shaders/separated-pair.wgsl?raw'),
            import('../shaders/separated.wgsl?raw'),
          ]);
          let screen = pair.default+'\n'+shader.default;
          const media = key.startsWith('separated-media');
          const mask = debug ? 7 : media ? Number(key.split('-')[2]) : 0;
          const transport = media || key.startsWith('separated-transport');
          if (transport || key.startsWith('separated-grid')) {
            const capacity = transport ? 8 : 4;
            const [phases,grid,readout,inline,noise] = await Promise.all([
              import('../shaders/grid-phase.wgsl?raw'),
              transport ? import('../shaders/separated-transport.wgsl?raw') : import('../shaders/separated-grid.wgsl?raw'),
              transport ? import('../shaders/separated-media.wgsl?raw') : undefined,
              transport ? import('../shaders/inline-media.wgsl?raw') : undefined,
              media ? import('../shaders/separated-noise.wgsl?raw') : undefined,
            ]);
            screen += '\nconst PHASE_CAPACITY = '+capacity+';\n'+phases.default+'\n'+grid.default+'\n'+(readout?.default ?? '');
            const visibility = GPUShaderStage.FRAGMENT | (computeMedia ? GPUShaderStage.COMPUTE : 0);
            layout = device.createBindGroupLayout({ entries: [
              ...UNIFORM_SIZES.map((minBindingSize,binding) => ({
                binding, visibility, buffer: { minBindingSize },
              })),
              { binding:4, visibility, buffer:{ type:'storage' } },
              ...(noise ? [
                { binding:5, visibility, texture:{ viewDimension:'3d' as const } },
                { binding:6, visibility, sampler:{} },
              ] : []),
            ] });
            scene.grid = { capacity,layout,full,half,noise:noise ? passes.materialNoise() : [] };
            if (noise) screen += '\n'+noise.default;
            if (computeMedia) batchSource = source(screen,media);
            if (inline) screen += '\n'+inline.default;
          }
          code = source(screen,media);
          constants = { IMAGINARY_CHARGE:Number(key.endsWith('-imaginary')),
            SIGNED_SKY:Number(transport), MAXIMAL_EXTENSION_MODE:Number(transport), DIAGNOSTICS_ENABLED:Number(debug), RADIATION_ENABLED:Number(media),
            CURVED_MEDIA:Number(media), DISK_ENABLED:mask & 1, JET_ENABLED:(mask >> 1) & 1,
            DENSE_STAR_ENABLED:(mask >> 2) & 1 };
        } else {
          code = source();
          constants = { IMAGINARY_CHARGE:1, SPATIAL_GRID_MODE:Number(key.split(':')[1]) };
        }
        scene.full = full.bindGroup;
        scene.half = half.bindGroup;
      }
      // Isolate the optional compute module. An unsupported compute entry
      // must not invalidate the separated fragment shader or change solvers.
      const prepareCompute = async () => {
        const [storage,entry] = await Promise.all([
          import('../shaders/media-storage.wgsl?raw'),import('../shaders/media-prepass.wgsl?raw'),
        ]);
        signal.throwIfAborted();
        const label = key+' / cs_trace';
        const module = await checkedModule(device,label,code+'\n'+storage.default+'\n'+entry.default);
        signal.throwIfAborted();
        // encode() sends spatial grids to the fragment path. All compute
        // kernels and the sparse resolve share this grid-free variant.
        // BeginMedia still gates the jet on emission.control.y.
        const specialization = { ...constants, MEDIA_GROUP_SIZE, JET_ENABLED: 1, GRID_FREE_MEDIA: 1 };
        const prepareBatch = async () => {
          const batch = await import('../shaders/media-batch.wgsl?raw');
          signal.throwIfAborted();
          const kernels = await checkedModule(device,key+' / batch',batchSource+'\n'+storage.default+'\n'+batch.default);
          signal.throwIfAborted();
          return MediaBatch.create(device,layout,passes.mediaOutputs,key,kernels,specialization);
        };
        const [trace,edges,batch] = await Promise.allSettled([
          device.createComputePipelineAsync({
            label, layout:device.createPipelineLayout({ bindGroupLayouts:[layout,passes.mediaOutputs] }),
            compute:{ module,entryPoint:'cs_trace',constants:specialization },
          }),
          SparseTrace.create(device,layout,background,passes.prepassLayout,key,module,specialization),
          prepareBatch(),
        ]);
        signal.throwIfAborted();
        if (trace.status === 'rejected') throw trace.reason;
        const media: MediaPrepass = { trace:trace.value,game:full.data.game };
        if (edges.status === 'fulfilled') {
          media.sparse = edges.value;
        } else {
          scene.computeWarning = '边缘补算管线失败，已改用分离变量片元补算。详情见控制台。';
          console.warn('边缘补算管线不可用，保留计算预追踪与分离变量片元合成',key,edges.reason);
        }
        if (batch.status === 'fulfilled') {
          media.batch = batch.value;
        } else {
          scene.computeWarning += '分批预追踪失败，已使用分离变量直接预追踪。详情见控制台。';
          console.warn('分批预追踪不可用，保留直接计算预追踪',key,batch.reason);
        }
        return media;
      };
      const compute = computeMedia ? prepareCompute().catch(error => {
        scene.computeWarning = '吸积盘计算管线失败，已使用分离变量片元预计算。详情见控制台。';
        if (!signal.aborted) console.warn('吸积盘计算管线不可用，继续使用分离变量片元预计算',key,error);
        return undefined;
      }) : undefined;
      const module = await checkedModule(device,key,code);
      signal.throwIfAborted();
      const configs = [
        { entryPoint:scene.grid ? 'fs_grid_composite' : 'fs_composite', layouts:[layout,background,passes.prepassLayout], formats:['rgba16float'] },
      ];
      if (!debug) configs.push({
        entryPoint:scene.grid ? 'fs_grid_prepass' : 'fs_prepass',
        layouts:[layout], formats:['rgba32float','rgba16float'],
      });
      const render = Promise.all(configs.map(config=>device.createRenderPipelineAsync({
        label: `${key} / ${config.entryPoint}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: config.layouts }),
        vertex: { module,entryPoint:'vs_main' },
        fragment: { module,entryPoint:config.entryPoint,constants,
          targets:config.formats.map(format=>({ format:format as GPUTextureFormat })) },
      })));
      const [[composite,prepass],media] = await Promise.all([render,compute]);
      signal.throwIfAborted();
      scene.compute = media;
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
    const prepass = p.prepass ? this.prepass : undefined;
    if (this.grid) {
      const { capacity,layout,full,half } = this.grid;
      const w = half.data.game[0], h = half.data.game[1];
      const limit = Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize);
      const cache = prepass && p.spatialGrid > 0;
      const size = gridPhaseBytes(cache ? w : 1,cache ? h : 1,limit,capacity);
      if (this.phases?.size !== size) {
        this.releasePhases();
        this.phases = device.createBuffer({ label:'Grid crossing phases',size,usage:GPUBufferUsage.STORAGE });
        this.full = full.withExtras(layout,{buffer:this.phases},...this.grid.noise);
        this.half = half.withExtras(layout,{buffer:this.phases},...this.grid.noise);
      }
    }
    if (this.system && (this.members !== p.holes || this.count !== p.holeCount || this.time !== p.binaryTime)) {
      device.queue.writeBuffer(this.system,0,packSystem(p.holes,p.holeCount,p.scene==='binary',p.binaryTime));
      this.members = p.holes;
      this.count = p.holeCount;
      this.time = p.binaryTime;
    }
    const media = prepass && p.spatialGrid <= 0 ? this.compute : undefined;
    if (!media) {
      this.compute?.batch?.release();
      this.compute?.sparse?.release();
    }
    passes.encodePrepared(encoder,target,this.full,this.half,background,prepass,true,this.composite,media);
  }

  releasePhases(): void {
    this.compute?.batch?.release();
    this.compute?.sparse?.release();
    this.phases?.destroy();
    this.phases = undefined;
  }

  dispose(): void {
    this.releasePhases();
    this.system?.destroy();
    this.orbit?.destroy();
  }
}

async function checkedModule(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  // Pop before awaiting so parallel variant builds never share a scope.
  device.pushErrorScope('validation');
  let module: GPUShaderModule;
  try {
    module = device.createShaderModule({ label,code });
  } catch (error) {
    await device.popErrorScope();
    throw error;
  }
  const [validation,info] = await Promise.all([device.popErrorScope(),module.getCompilationInfo()]);
  const errors = info.messages.filter(m=>m.type==='error');
  if (errors.length) throw new Error(errors.map(m=>`WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  if (validation) throw new Error(validation.message);
  return module;
}

async function loadOrbit(base: string,signal: AbortSignal): Promise<Float32Array<ArrayBuffer>> {
  const response = await fetch(`${base}binary-orbit.bin`,{ signal });
  if (!response.ok) throw new Error(`轨道数据 HTTP ${response.status}`);
  const rows = new Float32Array(await response.arrayBuffer());
  if (!(rows[0]<0 && rows[1]>0 && rows.length===4*(Math.ceil(rows[1])-rows[0]+2)) ||
      !rows.every(Number.isFinite)) throw new Error('双洞轨道数据无效');
  return rows;
}
