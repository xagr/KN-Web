import type { FrameProbe } from './frame-probe.ts';

// Per 8×8 tile the GPU writes a 64-bit lane mask and a base offset.
// The capacity limits queued work only. Overflow rays stay in fs_sparse_resolve.
const TILE = 8;
const REFINE_GROUP = 64;
const HIT_BYTES = 32; // PrepassOutput = two vec4f, no half-precision round trip.
const TILE_BYTES = 16;

interface SparseState {
  width: number;
  height: number;
  tiles: GPUBuffer;
  hits: GPUBuffer;
  pixels: GPUBuffer;
  groups: number;
  outputs: GPUBindGroup;
  inputs: GPUBindGroup;
}

export class SparseTrace {
  private state?: SparseState;

  private readonly device: GPUDevice;
  private readonly outputLayout: GPUBindGroupLayout;
  private readonly inputLayout: GPUBindGroupLayout;
  private readonly collect: GPUComputePipeline;
  private readonly refine: GPUComputePipeline;
  readonly resolve: GPURenderPipeline;

  private constructor(
    device: GPUDevice,
    outputLayout: GPUBindGroupLayout,
    inputLayout: GPUBindGroupLayout,
    collect: GPUComputePipeline,
    refine: GPUComputePipeline,
    resolve: GPURenderPipeline,
  ) {
    this.device = device;
    this.outputLayout = outputLayout;
    this.inputLayout = inputLayout;
    this.collect = collect;
    this.refine = refine;
    this.resolve = resolve;
  }

  static async create(device: GPUDevice, layout: GPUBindGroupLayout, background: GPUBindGroupLayout,
    inputLayout: GPUBindGroupLayout, key: string, module: GPUShaderModule, constants: Record<string,number>) {
    const visibility = GPUShaderStage.COMPUTE;
    const outputs = device.createBindGroupLayout({ entries: [
      { binding:9, visibility, buffer:{ type:'storage' } },
      { binding:10, visibility, buffer:{ type:'storage' } },
      { binding:11, visibility, buffer:{ type:'storage' } },
    ] });
    const saved = device.createBindGroupLayout({ entries:[1,2].map(binding=>({
      binding, visibility:GPUShaderStage.FRAGMENT, buffer:{ type:'read-only-storage' },
    })) });
    const [collect,refine,resolve] = await Promise.all([
      device.createComputePipelineAsync({
        label:key+' / cs_collect', layout:device.createPipelineLayout({ bindGroupLayouts:[layout,outputs,inputLayout] }),
        compute:{ module,entryPoint:'cs_collect',constants },
      }),
      device.createComputePipelineAsync({
        label:key+' / cs_refine', layout:device.createPipelineLayout({ bindGroupLayouts:[layout,outputs] }),
        compute:{ module,entryPoint:'cs_refine',constants },
      }),
      device.createRenderPipelineAsync({
        label:key+' / fs_sparse_resolve', layout:device.createPipelineLayout({ bindGroupLayouts:[layout,background,inputLayout,saved] }),
        vertex:{ module,entryPoint:'vs_main' },
        fragment:{ module,entryPoint:'fs_sparse_resolve',constants,targets:[{ format:'rgba16float' }] },
      }),
    ]);
    return new SparseTrace(device,outputs,saved,collect,refine,resolve);
  }

  release(): void {
    if (!this.state) return;
    this.state.tiles.destroy();
    this.state.hits.destroy();
    this.state.pixels.destroy();
    this.state = undefined;
  }

  private allocate(width: number, height: number): SparseState | undefined {
    const device = this.device;
    const limit = Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize);
    const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
    const columns = Math.ceil(width/TILE), rows = Math.ceil(height/TILE);
    const tileBytes = columns*rows*TILE_BYTES;
    // The queue stores one u32 per pixel with two 16-bit coordinates.
    const capacity = Math.min(Math.ceil(width*height/32),Math.floor(limit/HIT_BYTES),
      REFINE_GROUP*maxGroups);
    if (width > 65536 || height > 65536 || columns > maxGroups || rows > maxGroups ||
        tileBytes > limit || capacity < 1) return undefined;

    const tiles = device.createBuffer({ label:'Edge tile masks',size:tileBytes,usage:GPUBufferUsage.STORAGE });
    const hits = device.createBuffer({ label:'Edge ray results',size:HIT_BYTES*capacity,usage:GPUBufferUsage.STORAGE });
    const pixels = device.createBuffer({ label:'Edge count and pixel coordinates',size:4*(1+capacity),
      usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outputs = device.createBindGroup({ layout:this.outputLayout, entries:[
      { binding:9,resource:{buffer:tiles} },
      { binding:10,resource:{buffer:hits} },
      { binding:11,resource:{buffer:pixels} },
    ] });
    const inputs = device.createBindGroup({ layout:this.inputLayout, entries:[
      { binding:1,resource:{buffer:tiles} },
      { binding:2,resource:{buffer:hits} },
    ] });
    const groups = Math.ceil(capacity/REFINE_GROUP);
    return { width,height,tiles,hits,pixels,groups,outputs,inputs };
  }

  encode(encoder: GPUCommandEncoder, full: GPUBindGroup, prepass: GPUBindGroup,
    width: number, height: number, probe?: FrameProbe): GPUBindGroup | undefined {
    if (this.state?.width !== width || this.state.height !== height) {
      this.release();
      this.state = this.allocate(width,height);
      if (!this.state) return undefined;
    }
    const { pixels,groups,outputs,inputs } = this.state;
    // collect overwrites every tile and refine writes each referenced hit.
    // Reset just the global allocation counter before the next dispatch.
    encoder.clearBuffer(pixels,0,4);
    const collect = encoder.beginComputePass({ label:'Collect sparse retraces',
      timestampWrites:probe?.pass('collect',this.collect.label) });
    collect.setPipeline(this.collect);
    collect.setBindGroup(0,full);
    collect.setBindGroup(1,outputs);
    collect.setBindGroup(2,prepass);
    collect.dispatchWorkgroups(Math.ceil(width/TILE),Math.ceil(height/TILE));
    collect.end();
    const refine = encoder.beginComputePass({ label:'Sparse media integration',
      timestampWrites:probe?.pass('refine',this.refine.label) });
    refine.setPipeline(this.refine);
    refine.setBindGroup(0,full);
    refine.setBindGroup(1,outputs);
    refine.dispatchWorkgroups(groups);
    refine.end();
    return inputs;
  }
}
