import { createCubeFace } from './cubemap-data.ts';
import { loadUniverseFaces, SKYBOX_NAMES } from './cubemap-loader.ts';

export type BackgroundKind = 'sky' | 'grid';

export class Background {
  readonly layout: GPUBindGroupLayout;
  private readonly textures: GPUTexture[] = [];
  private readonly groups = new Map<BackgroundKind, GPUBindGroup>();
  private readonly device: GPUDevice;

  private readonly parentSignal: AbortSignal;
  private readonly baseUrl: string;
  private readonly mipShader: string;
  private readonly loading = new AbortController();
  private extensionPromise?: Promise<void>;
  private antiPromise?: Promise<void>;
  private antiSky?: GPUTexture;
  private baseSky?: GPUTexture;
  private extensionLoaded = false;
  private readonly abort = (): void => { this.loading.abort(); };

  private constructor(device: GPUDevice, parentSignal: AbortSignal, baseUrl: string, mipShader: string) {
    this.parentSignal = parentSignal;
    this.baseUrl = baseUrl;
    this.mipShader = mipShader;
    parentSignal.addEventListener('abort',this.abort,{ once: true });
    if (parentSignal.aborted) this.abort();
    this.device = device;
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: 'cube' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ...[2,3,4,5,6].map(binding => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: 'cube' as const } })),
    ] });
  }

  static async create(device: GPUDevice, signal: AbortSignal, onProgress: (count: number) => void,
    baseUrl: string, mipShader: string): Promise<Background> {
    const faces = await loadUniverseFaces(baseUrl,
      device.limits.maxTextureDimension2D,signal,onProgress,['universe0']);
    let background: Background | undefined;
    try {
      background = new Background(device,signal,baseUrl,mipShader);
      signal.throwIfAborted();
      device.pushErrorScope('validation');
      try {
        // NPGS uses R8G8B8A8Unorm and flipVertically=false, not an sRGB view.
        const sky = background.uploadSky('universe0',faces);
        const grid = background.allocate('grid', 256);
        background.baseSky = sky;
        // Unused extension bindings share universe0 until the real maps are ready.
        background.createGroup('sky',Array(6).fill(sky));
        background.createGroup('grid',Array(6).fill(grid));
        for (let face = 0; face < 6; face++) {
          device.queue.writeTexture({ texture: grid, origin: [0, 0, face] }, createCubeFace(face, 256),
            { bytesPerRow: 1024, rowsPerImage: 256 }, [256, 256, 1]);
        }
        await background.generateMips(background.textures,signal);
      } finally {
        const error = await device.popErrorScope();
        if (error) throw new Error(`星空 GPU 上传失败：${error.message}`);
      }
      signal.throwIfAborted();
      return background;
    } catch (error) {
      background?.dispose();
      throw error;
    } finally {
      faces.forEach((face) => face.close());
    }
  }

  get extensionReady(): boolean { return this.extensionLoaded; }

  get antiverseReady(): boolean { return !!this.antiSky; }

  ensureAntiverse(): Promise<void> {
    if (this.extensionPromise) return this.extensionPromise;
    return this.antiPromise ??= this.loadExtension(()=>{},true).catch(error => {
      this.antiPromise = undefined;
      throw error;
    });
  }

  ensureExtension(onProgress: (count: number) => void = () => {}): Promise<void> {
    // Concurrent toggles share the same request; completed textures stay cached.
    if (!this.extensionPromise) {
      this.extensionPromise = this.loadExtension(onProgress).catch(error => {
        this.extensionPromise = undefined;
        throw error;
      });
    }
    return this.extensionPromise;
  }

  private async loadExtension(onProgress: (count: number) => void, antiOnly = false): Promise<void> {
    if (!antiOnly && this.antiPromise) await this.antiPromise;
    const signal = this.loading.signal;
    signal.throwIfAborted();
    const names = antiOnly ? SKYBOX_NAMES.slice(1,2) : SKYBOX_NAMES.slice(this.antiSky ? 2 : 1);
    const faces = await loadUniverseFaces(this.baseUrl,this.device.limits.maxTextureDimension2D,
      signal,onProgress,names);
    const firstTexture = this.textures.length;
    try {
      signal.throwIfAborted();
      this.device.pushErrorScope('validation');
      let skies: GPUTexture[];
      try {
        skies = names.map((name,index) => this.uploadSky(name,faces.slice(index*6,index*6+6)));
        await this.generateMips(skies,signal);
      } finally {
        const error = await this.device.popErrorScope();
        if (error) throw new Error(`星空 GPU 上传失败：${error.message}`);
      }
      signal.throwIfAborted();
      const anti = this.antiSky ?? skies[0];
      const other = antiOnly ? Array(4).fill(this.baseSky!) : this.antiSky ? skies : skies.slice(1);
      this.createGroup('sky',[this.baseSky!,anti,...other]);
      this.antiSky = anti;
      this.extensionLoaded = !antiOnly;
    } catch (error) {
      this.textures.splice(firstTexture).forEach(texture => texture.destroy());
      throw error;
    } finally {
      faces.forEach(face => face.close());
    }
  }

  private uploadSky(name: string, faces: ImageBitmap[]): GPUTexture {
    const sky = this.allocate(name,faces[0].width);
    faces.forEach((source,face) => this.device.queue.copyExternalImageToTexture(
      { source,flipY:false },{ texture:sky,origin:[0,0,face],premultipliedAlpha:false },
      [source.width,source.height,1],
    ));
    return sky;
  }

  private allocate(kind: string, size: number): GPUTexture {
    const texture = this.device.createTexture({ label: `${kind} cubemap`, size: [size, size, 6],
      mipLevelCount: 2, format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    this.textures.push(texture);
    return texture;
  }

  private createGroup(kind: BackgroundKind, skies: GPUTexture[]): void {
    const bindings = [0,2,3,4,5,6];
    this.groups.set(kind,this.device.createBindGroup({ layout:this.layout,entries: [
      ...skies.map((texture,index) => ({binding:bindings[index],resource:texture.createView({dimension:'cube'})})),
      {binding:1,resource:this.device.createSampler({minFilter:'linear',magFilter:'linear',mipmapFilter:'linear',lodMinClamp:0,lodMaxClamp:1})},
    ] }));
  }

  private async generateMips(textures: readonly GPUTexture[], signal: AbortSignal): Promise<void> {
    const module = this.device.createShaderModule({ label: 'Cubemap mip 1', code: this.mipShader });
    const pipeline = await this.device.createRenderPipelineAsync({ layout: 'auto',
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
    });
    signal.throwIfAborted();
    const encoder = this.device.createCommandEncoder({ label: 'Cubemap downsample' });
    for (const texture of textures) for (let face = 0; face < 6; face++) {
      const view = { dimension: '2d' as const, baseArrayLayer: face, arrayLayerCount: 1, mipLevelCount: 1 };
      const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: texture.createView({ ...view, baseMipLevel: 0 }) },
      ] });
      const pass = encoder.beginRenderPass({ colorAttachments: [{
        view: texture.createView({ ...view, baseMipLevel: 1 }), loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      pass.end();
    }
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
  }

  bindGroup(kind: BackgroundKind): GPUBindGroup { return this.groups.get(kind)!; }
  dispose(): void {
    this.parentSignal.removeEventListener('abort',this.abort);
    this.abort();
    this.textures.splice(0).forEach(texture => texture.destroy());
    this.groups.clear();
  }
}
