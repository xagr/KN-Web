import type { MediaBatch } from './media-batch.ts';
import type { SparseTrace } from './sparse.ts';
import { createMaterialNoise } from './material-noise.ts';
import type { FrameProbe } from './frame-probe.ts';
import type { Parameters } from '../physics/parameters.ts';
import { radiationVariant } from './radiation-variants.ts';

export const MEDIA_GROUP_SIZE = 8;

export interface MediaPrepass {
  trace: GPUComputePipeline;
  sparse?: SparseTrace;
  batch?: MediaBatch;
  // Live full-size game uniform. Twice the half size loses an odd border.
  game: Float32Array;
}

const PREPASS_FORMATS = ['rgba32float','rgba16float'] as const;
type GridMode = Parameters['spatialGrid'];
const GRID_MODES: readonly GridMode[] = [-1, 0, 1, 2];

export class ScenePasses {
  probe?: FrameProbe;
  readonly prepassLayout: GPUBindGroupLayout;
  private readonly device: GPUDevice;
  private readonly pipelines = new Map<string, GPURenderPipeline[]>();
  private readonly diagnosticPipelines = new Map<string, Partial<Record<string, GPURenderPipeline>>>();
  private readonly radiationPipelines = new Map<string, GPURenderPipeline[]>();
  private readonly radiationRequests = new Set<string>();
  private compileRadiation?: (mode: GridMode, mask: number) => Promise<GPURenderPipeline[]>;
  private disposed = false;
  private noise?: ReturnType<typeof createMaterialNoise>;

  // Shared by both passes and all lazily compiled material variants.
  materialNoise(): GPUBindingResource[] {
    const noise = this.noise ??= createMaterialNoise(this.device);
    return [noise.view,noise.sampler];
  }
  private textures: GPUTexture[] = [];
  private group?: GPUBindGroup;
  private storageGroup?: GPUBindGroup;
  private storageLayout?: GPUBindGroupLayout;
  private size = '';

  // Group 1 bindings 0–6 belong to the sky in the fragment entry points.
  get mediaOutputs(): GPUBindGroupLayout {
    return this.storageLayout ??= this.device.createBindGroupLayout({
      entries: PREPASS_FORMATS.map((format,i) => ({
        binding: 7+i, visibility: GPUShaderStage.COMPUTE, storageTexture: { format },
      })),
    });
  }

  private constructor(device: GPUDevice) {
    this.device = device;
    this.prepassLayout = device.createBindGroupLayout({ entries: [0,1].map(binding => ({
      binding, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' },
    })) });
  }

  static async create(device: GPUDevice, uniforms: GPUBindGroupLayout, background: GPUBindGroupLayout, code: string): Promise<ScenePasses> {
    const scene = new ScenePasses(device);
    const module = device.createShaderModule({ label: 'NPGS prepass / composite / full trace', code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(errors.map(m => `WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    const configs = [
      { entry: 'fs_main', layouts: [uniforms,background], formats: ['rgba16float'] },
      { entry: 'fs_prepass', layouts: [uniforms], formats: ['rgba32float','rgba16float'] },
      { entry: 'fs_composite', layouts: [uniforms,background,scene.prepassLayout], formats: ['rgba16float'] },
    ];
    // Cache the dynamic path plus an extension-off variant for ordinary rendering.
    // Keep dynamic diagnostics available wherever specialization is not selected.
    // These reference variants are available before rendering starts.
    const referenceVariants = GRID_MODES.flatMap(mode => [false,true].flatMap(diagnostics =>
      [false,true].flatMap(radiation => (diagnostics ? [true] : [false,true]).flatMap(extension =>
        configs.map(config => ({ mode, diagnostics, radiation, extension, diagnostic: -1, ...config }))))));
    // Full trace stays on the dynamic reference. Diagnostic 6 specializes only
    // its prepass without radiation; keep derivative-based composite colors intact.
    const optimizedVariants = GRID_MODES.flatMap(mode => [false,true].flatMap(radiation =>
      [3,6].flatMap(diagnostic => configs.filter(config =>
        diagnostic === 3 ? config.entry !== 'fs_main' : !radiation && config.entry === 'fs_prepass')
        .map(config => ({ mode, diagnostics: true, radiation, extension: true, diagnostic, ...config })))));
    const variants = [...referenceVariants,...optimizedVariants];
    const results = await Promise.allSettled(variants.map(async config => device.createRenderPipelineAsync({
      label: `${config.entry} / grid ${config.mode} / diagnostics ${config.diagnostics} / radiation ${config.radiation} / extension ${config.extension} / diagnostic ${config.diagnostic}`, layout: device.createPipelineLayout({ bindGroupLayouts: config.layouts }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: config.entry, constants: {
        SPATIAL_GRID_MODE: config.mode, DIAGNOSTICS_ENABLED: Number(config.diagnostics), RADIATION_ENABLED: Number(config.radiation),
        MAXIMAL_EXTENSION_MODE: Number(config.extension), DIAGNOSTIC_MODE: config.diagnostic,
      },
        targets: config.formats.map(format => ({ format: format as GPUTextureFormat })) },
    })));
    for (const result of results) if (result.status === 'rejected') throw result.reason;
    for (let index = 0; index < referenceVariants.length; index += configs.length) {
      const { mode, diagnostics, radiation, extension } = variants[index];
      scene.pipelines.set(`${mode},${diagnostics},${radiation},${extension}`,
        results.slice(index,index+configs.length).map(result => (result as PromiseFulfilledResult<GPURenderPipeline>).value));
    }
    optimizedVariants.forEach((config,index) => {
      const key = `${config.mode},${config.radiation},${config.diagnostic}`;
      const pipelines = scene.diagnosticPipelines.get(key) ?? {};
      pipelines[config.entry] = (results[referenceVariants.length+index] as PromiseFulfilledResult<GPURenderPipeline>).value;
      scene.diagnosticPipelines.set(key,pipelines);
    });
    // Compile only combinations actually used. Publish a complete set atomically;
    // frames keep using the reference until every pass is ready.
    scene.compileRadiation = async (mode, mask) => {
      const compiled = await Promise.allSettled(configs.map(config => device.createRenderPipelineAsync({
        label: `${config.entry} / grid ${mode} / radiation modules ${mask}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: config.layouts }),
        vertex: { module, entryPoint: 'vs_main' },
        fragment: { module, entryPoint: config.entry, constants: {
          SPATIAL_GRID_MODE: mode, DIAGNOSTICS_ENABLED: 0, RADIATION_ENABLED: 1,
          MAXIMAL_EXTENSION_MODE: 0, DIAGNOSTIC_MODE: -1,
          DISK_ENABLED: Number((mask & 1) !== 0), JET_ENABLED: Number((mask & 2) !== 0), DENSE_STAR_ENABLED: 0,
        }, targets: config.formats.map(format => ({ format: format as GPUTextureFormat })) },
      })));
      for (const result of compiled) if (result.status === 'rejected') throw result.reason;
      return compiled.map(result => (result as PromiseFulfilledResult<GPURenderPipeline>).value);
    };
    return scene;
  }

  resize(width: number,height: number): void {
    const size = `${width},${height}`;
    if (this.size === size) return;
    this.clearAttachments(); this.size = size;
    this.textures = PREPASS_FORMATS.map((format,index) => this.device.createTexture({
      label: index === 0 ? 'Prepass direction × shift / status' : 'Prepass accumulated color',
      size: [width,height], format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    }));
    this.group = this.device.createBindGroup({ layout: this.prepassLayout, entries: this.textures.map((texture,binding) => ({ binding, resource: texture.createView() })) });
  }

  encode(encoder: GPUCommandEncoder, target: GPUTextureView, full: GPUBindGroup, half: GPUBindGroup, background: GPUBindGroup, usePrepass: boolean, lensView = false, gridMode: GridMode = 0, diagnostics = false, radiation = false, extension = false, specializeExtension = true, diagnosticMode: Parameters['nativeDebug'] = 0, specializeDiagnostics = true, modules = 7, specializeRadiation = true): void {
    // The dynamic variant also provides a like-for-like comparison while off.
    const dynamicExtension = extension || diagnostics || !specializeExtension;
    let pipelines = this.pipelines.get(`${gridMode},${diagnostics},${radiation},${dynamicExtension}`)!;
    const mask = radiation ? radiationVariant(modules,dynamicExtension,specializeRadiation) : 7;
    if (mask !== 7 && !this.disposed) {
      const key = `${gridMode},${mask}`;
      const cached = this.radiationPipelines.get(key);
      if (cached) pipelines = cached;
      else if (!this.radiationRequests.has(key)) {
        this.radiationRequests.add(key);
        void this.compileRadiation!(gridMode,mask).then(compiled => {
          if (!this.disposed) this.radiationPipelines.set(key,compiled);
        }).catch(() => {
          // Unsupported compilation keeps the working reference without retrying
          // each frame. Device-loss reporting remains owned by Renderer.
        });
      }
    }
    const optimized = specializeDiagnostics && diagnostics && usePrepass && !extension
      ? this.diagnosticPipelines.get(`${gridMode},${radiation},${diagnosticMode}`) : undefined;
    const composite = usePrepass || lensView;
    this.encodePrepared(encoder,target,full,half,background,usePrepass,composite,
      optimized?.fs_prepass ?? pipelines[1],composite ? optimized?.fs_composite ?? pipelines[2] : pipelines[0]);
  }

  encodePrepared(encoder: GPUCommandEncoder, target: GPUTextureView, full: GPUBindGroup,
    half: GPUBindGroup, background: GPUBindGroup, usePrepass: boolean, composite: boolean,
    prepass: GPURenderPipeline, output: GPURenderPipeline, media?: MediaPrepass): void {
    let edges: GPUBindGroup | undefined;
    if (usePrepass && media) {
      const {trace, batch, sparse, game} = media;
      const outputs = this.storageGroup ??= this.device.createBindGroup({
        layout: this.mediaOutputs,
        entries: this.textures.map((texture,i) => ({ binding: 7+i, resource: texture.createView() })),
      });
      const pass = encoder.beginComputePass({ label: 'Half resolution media prepass',
        timestampWrites: this.probe?.pass('prepass',batch?.label ?? trace.label) });
      const { width,height } = this.textures[0];
      if (batch) {
        batch.encode(pass,half,outputs,width,height);
      } else {
        pass.setPipeline(trace);
        pass.setBindGroup(0,half);
        pass.setBindGroup(1,outputs);
        pass.dispatchWorkgroups(Math.ceil(width/MEDIA_GROUP_SIZE),Math.ceil(height/MEDIA_GROUP_SIZE));
      }
      pass.end();
      if (sparse) {
        edges = sparse.encode(encoder,full,this.group!,game[0],game[1],this.probe);
        if (edges) output = sparse.resolve;
      }
    } else if (usePrepass) {
      const pass = encoder.beginRenderPass({ label: 'Half resolution KN prepass',
        timestampWrites: this.probe?.pass('prepass',prepass.label), colorAttachments: this.textures.map(texture => ({
        view: texture.createView(), clearValue: { r: 0,g: 0,b: 0,a: 0 }, loadOp: 'clear', storeOp: 'store',
      })) });
      pass.setPipeline(prepass); pass.setBindGroup(0,half); pass.draw(3); pass.end();
    }
    const pass = encoder.beginRenderPass({ label: usePrepass ? 'Full resolution KN composite' : 'Full resolution trace / diagnostic',
      timestampWrites: this.probe?.pass(usePrepass ? 'composite' : 'full',output.label),
      colorAttachments: [{ view: target, clearValue: { r: 0,g: 0,b: 0,a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(output); pass.setBindGroup(0,full); pass.setBindGroup(1,background);
    if (composite) pass.setBindGroup(2,this.group!);
    if (edges) pass.setBindGroup(3,edges);
    pass.draw(3); pass.end();
  }

  private clearAttachments(): void {
    this.textures.forEach(texture => texture.destroy());
    this.textures = [];
    this.group = undefined;
    this.storageGroup = undefined;
    this.size = '';
  }

  dispose(): void {
    this.disposed = true; this.clearAttachments();
    this.noise?.texture.destroy();
    this.radiationPipelines.clear(); this.radiationRequests.clear(); this.compileRadiation = undefined;
    this.pipelines.clear(); this.diagnosticPipelines.clear();
  }
}
