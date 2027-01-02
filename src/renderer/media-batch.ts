// Reuse a bounded chord buffer across batches of 8×8 tiles. Overflow rays
// run the original integrator in cs_retrace before the next batch starts.
// Six direct chords per ray and an equally sized pool of two-chord
// pages. Longer trajectories can use the shared pool or direct tracing.
const CHORDS_PER_RAY = 12;
const CHORD_BUDGET = 128*1024*1024;
const TILE = 8;
const RAY_BYTES = 48;
const CHORD_BYTES = 96;
const PARAM_BYTES = 16;

interface BatchState {
  width: number;
  height: number;
  tiles: number;
  groups: number;
  pitch: number;
  params: GPUBuffer;
  rays: GPUBuffer;
  chords: GPUBuffer;
  group: GPUBindGroup;
}

export class MediaBatch {
  readonly label: string;
  private readonly device: GPUDevice;
  private readonly layout: GPUBindGroupLayout;
  private readonly pipelines: GPUComputePipeline[];
  private state?: BatchState;

  private constructor(device: GPUDevice, layout: GPUBindGroupLayout, pipelines: GPUComputePipeline[]) {
    this.device = device;
    this.layout = layout;
    this.pipelines = pipelines;
    this.label = pipelines[0].label+' + cs_shade + cs_retrace';
  }

  static async create(device: GPUDevice, uniforms: GPUBindGroupLayout, outputs: GPUBindGroupLayout,
    key: string, module: GPUShaderModule, constants: Record<string,number>): Promise<MediaBatch> {
    const visibility = GPUShaderStage.COMPUTE;
    const layout = device.createBindGroupLayout({ entries: [
      { binding:2, visibility, buffer:{ type:'uniform', hasDynamicOffset:true, minBindingSize:PARAM_BYTES } },
      { binding:3, visibility, buffer:{ type:'storage' } },
      { binding:4, visibility, buffer:{ type:'storage' } },
    ] });
    const shared = device.createPipelineLayout({ bindGroupLayouts:[uniforms,outputs,layout] });
    const pipelines = await Promise.all(['cs_record','cs_shade','cs_retrace'].map(entryPoint =>
      device.createComputePipelineAsync({
        label:key+' / '+entryPoint, layout:shared,
        compute:{ module,entryPoint,constants:{ ...constants,RECORD_CHORDS:Number(entryPoint==='cs_record') } },
      })));
    return new MediaBatch(device,layout,pipelines);
  }

  release(): void {
    if (!this.state) return;
    this.state.params.destroy();
    this.state.rays.destroy();
    this.state.chords.destroy();
    this.state = undefined;
  }

  private allocate(width: number, height: number): BatchState {
    const device = this.device;
    const limits = device.limits;
    const columns = Math.ceil(width/TILE);
    const tiles = columns*Math.ceil(height/TILE);
    const limit = Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize);
    const bytesPerTile = TILE*TILE*CHORD_BYTES*CHORDS_PER_RAY;
    const groups = Math.min(tiles,limits.maxComputeWorkgroupsPerDimension,
      Math.floor(Math.min(limit,CHORD_BUDGET)/bytesPerTile));
    if (groups<1) throw new RangeError('设备缓冲区无法容纳一个预追踪块');
    const stride = groups*TILE*TILE;
    const alignment = limits.minUniformBufferOffsetAlignment;
    const pitch = Math.ceil(PARAM_BYTES/alignment)*alignment;
    const size = Math.ceil(tiles/groups)*pitch;
    if (size>limits.maxBufferSize) throw new RangeError('预追踪批次参数超出设备缓冲区限制');

    // Keep the full stride even on the final partial batch. All three
    // dispatches must address the same per-chord planes in scratch storage.
    // Large targets often span different numbers of batches while using
    // exactly the same scratch capacity. Keep that storage on resize.
    if (this.state?.groups!==groups) this.release();
    const params = device.createBuffer({ label:'Media batch parameters',size,
      usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true });
    const words = new Uint32Array(params.getMappedRange());
    for (let base=0, offset=0; base<tiles; base+=groups, offset+=pitch) {
      words.set([base,columns,stride],offset/4);
    }
    params.unmap();
    // The page counter precedes the 16-byte aligned array of MediaRay.
    const rays = this.state?.rays ?? device.createBuffer({ label:'Media rays',size:16+stride*RAY_BYTES,usage:GPUBufferUsage.STORAGE });
    const chords = this.state?.chords ?? device.createBuffer({ label:'Media chords',size:stride*CHORDS_PER_RAY*CHORD_BYTES,usage:GPUBufferUsage.STORAGE });
    const group = device.createBindGroup({ layout:this.layout, entries:[
      { binding:2,resource:{ buffer:params,size:PARAM_BYTES } },
      { binding:3,resource:{ buffer:rays } },
      { binding:4,resource:{ buffer:chords } },
    ] });
    this.state?.params.destroy();
    return { width,height,tiles,groups,pitch,params,rays,chords,group };
  }

  encode(pass: GPUComputePassEncoder, half: GPUBindGroup, outputs: GPUBindGroup,
    width: number, height: number): void {
    if (this.state?.width!==width || this.state.height!==height) {
      if (width<=0 || height<=0) { this.release(); return; }
      this.state = this.allocate(width,height);
    }
    const { tiles,groups,pitch,group } = this.state;
    pass.setBindGroup(0,half);
    pass.setBindGroup(1,outputs);
    for (let base=0, offset=0; base<tiles; base+=groups, offset+=pitch) {
      pass.setBindGroup(2,group,[offset]);
      const count = Math.min(groups,tiles-base);
      for (const pipeline of this.pipelines) {
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(count);
      }
    }
  }
}
