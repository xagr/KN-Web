import type { FrameCapture, FrameProbe } from './frame-probe.ts';
import { OptionalScene, optionalKey, separatedDiagnostic, hamiltonKey, horizonCompanion, needsAntiverse } from './optional-scenes.ts';
import singleScreen from '../shaders/single-screen.wgsl?raw';
import prepassShader from '../shaders/prepass.wgsl?raw';
import { radiationMask } from './radiation-variants.ts';
import { ScenePasses } from './scene-passes.ts';
import { renderSize } from './render-size.ts';
import spectrumShader from '../shaders/spectrum.wgsl?raw';
import hdrShader from '../shaders/hdr.wgsl?raw';
import postShader from '../shaders/post.wgsl?raw';
import { PostProcessing } from './post-processing.ts';
import { TemporalState } from './temporal.ts';
import { advanceObserverFrame, lensChanged, trajectoryReadout, type TrajectoryReadout } from './observer-frame.ts';
import { ObserverTrajectory, scrollObserverThrust, type BoostDirection, type TetradFrame } from '../physics/observer-trajectory.ts';
import { prepassFrame } from './uniform-layout.ts';
import fullscreenShader from '../shaders/fullscreen.wgsl?raw';
import commonShader from '../shaders/common.wgsl?raw';
import geometryShader from '../shaders/geometry.wgsl?raw';
import coordinatesShader from '../shaders/coordinates.wgsl?raw';
import diagnosticsShader from '../shaders/diagnostics.wgsl?raw';
import gridShader from '../shaders/grid.wgsl?raw';
import emissionShader from '../shaders/emission.wgsl?raw';
import denseStarShader from '../shaders/dense-star.wgsl?raw';
import geodesicShader from '../shaders/geodesic.wgsl?raw';
import extensionShader from '../shaders/extension.wgsl?raw';
import backgroundShader from '../shaders/background.wgsl?raw';
import { Background } from './background.ts';
import cubemapMipShader from '../shaders/cubemap-mip.wgsl?raw';
import { Camera, type CameraMode, type Vec3 } from '../camera/camera.ts';
import { CameraInput } from '../camera/input.ts';
import { diagnosticMode, type Parameters } from '../physics/parameters.ts';
import { physicalSheet, UniverseState } from '../physics/universe-state.ts';
import { UniformBuffers } from './buffers.ts';
import { WEBGPU_REQUIREMENTS } from './webgpu-support.ts';
import { FrameLoop } from './frame-loop.ts';

function sceneSource(screen = singleScreen, noiseLut = false): string {
  // The procedural definitions remain self-contained for RK4 and offline probes.
  const material = noiseLut ? emissionShader.replace(/fn PerlinNoise(1D)?\(/g,'fn ProceduralNoise$1(') : emissionShader;
  return [commonShader,geometryShader,coordinatesShader,diagnosticsShader,gridShader,material,
    denseStarShader,geodesicShader,extensionShader,backgroundShader,spectrumShader,hdrShader,
    fullscreenShader,screen,prepassShader].join('\n');
}

export interface RendererStats {
  width: number;
  height: number;
  prepassWidth: number;
  prepassHeight: number;
  prepassEnabled: boolean;
  fps: number | null;
  integrator: string;
  solverWarning: string;
  pipeline: string;
  temporalWeight: number | null;
  observerStatus: string;
  negativeReception: boolean;
  trajectory?: TrajectoryReadout;
  time: number;
  position: Vec3;
  direction: Vec3;
}

export interface RendererCallbacks {
  onReady: (adapter: string) => void;
  onStats: (stats: RendererStats) => void;
  onError: (message: string) => void;
  onVerification: (message: string) => void;
  onCameraMode: (mode: CameraMode) => void;
  onLoading: (message: string) => void;
}

export class Renderer {
  private device?: GPUDevice;
  private context?: GPUCanvasContext;
  private scene?: ScenePasses;
  private prepassUniforms?: UniformBuffers;
  private halfSize: [number,number] = [1,1];
  private usePrepass = false;
  private submittedPipeline = 'auxiliary';
  private submittedDiagnostic: Parameters['nativeDebug'] = 0;
  private loop?: FrameLoop;
  private disposed = false;
  private lastStatsTime = -Infinity;
  private lastFrameTime?: number;
  private elapsedTime = 0;
  private simulationTime = 0;
  private deltaTime = 0;
  private realDeltaTime = 0;
  private uniforms?: UniformBuffers;
  private background?: Background;
  private readonly optional = new Map<string,OptionalScene>();
  // Failures belong to this device and the requested variant, never to
  // the user's preferred solver or to unrelated single-hole pipelines.
  private readonly failedSeparated = new Set<string>();
  private antiverseFailed = false;
  private solverWarning = '';
  private activeKey = '';
  private activeScene?: OptionalScene;
  private lastHoles?: Parameters['holes'];
  private lastCount = 0;
  private lastBinaryTime = 0;
  private lastExtension?: boolean;
  private lastGrid?: Parameters['spatialGrid'];
  private sceneLoading?: Promise<void>;
  private input?: CameraInput;
  private verifying = false;
  private readonly loading = new AbortController();
  private post?: PostProcessing;
  private readonly temporal = new TemporalState();
  private temporalFrame = { weight: 1, jitter: [0, 0] as [number, number] };
  private postActive = false;
  private trajectory?: ObserverTrajectory;
  private suspendedTrajectory?: ObserverTrajectory;
  private lastTetrad?: TetradFrame;
  private readonly universe = new UniverseState();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly parameters: Parameters,
    private readonly camera: Camera,
    private readonly callbacks: RendererCallbacks,
    private readonly capture?: FrameCapture,
  ) {}

  async start(): Promise<void> {
    try {
      if (!window.isSecureContext) {
        throw new Error('当前连接不安全，无法启用 WebGPU。请使用 HTTPS，或在本机通过 localhost / 127.0.0.1 打开页面。');
      }
      if (!navigator.gpu) {
        throw new Error(`当前浏览器或操作系统未提供 WebGPU。${WEBGPU_REQUIREMENTS}`);
      }
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (this.disposed) return;
      if (!adapter) throw new Error('浏览器提供了 WebGPU，但未能连接可用 GPU。请检查系统版本、显卡驱动和浏览器硬件加速设置，然后重试。');

      const timestamps = this.capture?.gpuTimestamps && adapter.features.has('timestamp-query');
      const device = await adapter.requestDevice({ label: 'KN Phase 6 device',
        requiredFeatures: timestamps ? ['timestamp-query'] : [],
      });
      if (this.disposed) {
        device.destroy();
        return;
      }
      this.device = device;
      void device.lost.then((info) => {
        if (!this.disposed) this.fail(`GPU 设备连接已丢失（${info.reason}）：${info.message || '请重新初始化。'}`);
      });
      device.addEventListener('uncapturederror', (event) => {
        if (!this.disposed) this.fail(`WebGPU 错误：${event.error.message}`);
      });

      const context = this.canvas.getContext('webgpu');
      if (!context) throw new Error('当前浏览器无法创建 WebGPU 画布，请更新浏览器与操作系统后重试。');
      this.context = context;
      const format = navigator.gpu.getPreferredCanvasFormat();
      context.configure({ device, format, alphaMode: 'opaque' });
      this.uniforms = new UniformBuffers(device);
      this.prepassUniforms = new UniformBuffers(device);
      this.callbacks.onLoading('正在加载星空 · 0 / 6');
      const background = await Background.create(device, this.loading.signal, (count) => {
        if (!this.disposed) this.callbacks.onLoading(`正在加载星空 · ${count} / 6`);
      }, `${import.meta.env.BASE_URL}cubemaps/`,cubemapMipShader);
      if (this.disposed) { background.dispose(); return; }
      this.background = background;
      this.callbacks.onLoading('星空已上传，正在编译透镜管线…');

      this.scene = await ScenePasses.create(device,this.uniforms.layout,this.background.layout,sceneSource());
      if (this.disposed) { this.scene.dispose(); return; }

      const post = await PostProcessing.create(device, format, postShader);
      if (this.disposed) { post.dispose(); return; }
      this.post = post;

      if (this.disposed) return;
      // Controls can change while the initial pipelines compile.
      this.camera.setMass(this.parameters.massSolar);
      const clock = this.capture?.fixedClock;
      if (clock) {
        this.elapsedTime = clock.elapsed;
        this.simulationTime = clock.simulation;
      }
      // Resolve again after each async load so a control change never draws
      // the first frame with an incompatible pipeline.
      while (!this.disposed) {
        const key = this.sceneKey();
        const pendingSky = this.pendingSky();
        if (pendingSky || (key && !this.optional.has(key))) {
          try {
            if (pendingSky) await this.loadExtensionBackground(pendingSky);
            else await this.loadScene(key);
          } catch (error) {
            if (!this.recoverLoad(key,pendingSky,error)) throw error;
          }
          continue;
        }
        this.activeKey = key;
        this.activeScene = this.optional.get(key);
        device.pushErrorScope('validation');
        const submitted = this.draw();
        const validationError = await device.popErrorScope();
        if (submitted === false) continue;
        if (validationError) throw new Error(validationError.message);
        break;
      }
      if (this.disposed) return;
      await device.queue.onSubmittedWorkDone();
      if (this.disposed) return;
      await this.verifyUniforms();
      if (this.disposed) return;
      if (!clock) this.input = new CameraInput(this.canvas, this.camera, this.callbacks.onCameraMode, () => this.parameters.scene === 'single' && this.parameters.observerMode === -1, {
        toggle: () => { if (this.parameters.scene !== 'single') return; this.parameters.observerMode = this.parameters.observerMode === -1 ? 0 : -1;this.prepareTrajectory(); },
        scroll: notches => { this.parameters.observerThrust = scrollObserverThrust(this.parameters.observerThrust,notches); },
        bridge: () => this.crossLightCone(),
        lens: () => this.trajectory,
        fovDegrees: () => this.parameters.fovDegrees,
      });
      this.callbacks.onCameraMode(this.camera.mode);

      const info = adapter.info;
      this.callbacks.onReady(info.description || [info.vendor, info.architecture].filter(Boolean).join(' / ') || 'WebGPU 设备（浏览器未公开型号）');
      this.loop = new FrameLoop({
        draw: this.frame,
        waitForGpu: () => device.queue.onSubmittedWorkDone(),
        completed: (time, updated) => {
          const interval = this.trajectory?.bridgeActive ? 50 : 500;
          if (updated || time - this.lastStatsTime >= interval) this.reportStats(time);
        },
        failed: error => this.fail(error instanceof Error ? error.message : String(error)),
      });
      this.reportStats(performance.now());
      document.addEventListener('visibilitychange', this.onVisibilityChange);
      if (!document.hidden) this.loop.start();
    } catch (error) {
      if (!this.disposed) this.fail(error instanceof Error ? error.message : String(error));
    }
  }

  dispose(): void {
    this.disposed = true;
    this.loading.abort();
    this.loop?.dispose();
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.input?.dispose();
    this.uniforms?.dispose();
    this.prepassUniforms?.dispose();
    for (const scene of this.optional.values()) scene.dispose();
    this.optional.clear();
    this.scene?.dispose();
    this.background?.dispose();
    this.post?.dispose();
    this.context?.unconfigure();
    this.device?.destroy();
  }

  async verifyUniforms(): Promise<void> {
    if (this.disposed || !this.uniforms || this.verifying) return;
    this.verifying = true;
    this.callbacks.onVerification('正在通过 WGSL 读取参数…');
    try {
      this.updateUniforms();
      const fullCount = await this.uniforms.verify();
      if (this.disposed) return;
      const halfCount = await this.prepassUniforms!.verify();
      const count = fullCount + halfCount;
      if (!this.disposed) this.callbacks.onVerification(`GPU 回读通过 · ${count} 个分量（全 / 半分辨率）一致`);
    } catch (error) {
      if (!this.disposed) this.fail(error instanceof Error ? error.message : String(error));
    } finally {
      this.verifying = false;
    }
  }

  resetCamera(): void {
    this.input?.clear();
    this.camera.setMass(this.parameters.massSolar);
    this.camera.reset();
    if (this.parameters.scene !== 'single') this.camera.teleportOrbit(0,73,32);
    this.temporal.reset();
    this.trajectory = undefined;
    this.suspendedTrajectory = undefined;
    this.lastTetrad = undefined;
    this.universe.reset();
    this.callbacks.onCameraMode(this.camera.mode);
  }

  private fail(message: string): void {
    this.dispose();
    this.callbacks.onError(message);
  }

  private readonly onVisibilityChange = (): void => {
    this.loop?.pause();
    this.lastFrameTime = undefined;
    this.realDeltaTime = 0;
    this.lastStatsTime = -Infinity;
    this.temporal.reset();
    if (this.disposed) return;
    this.reportStats(performance.now());
    if (!document.hidden && !this.sceneLoading) this.loop?.start();
  };

  private readonly frame = (time: number): void | ((completed: number) => void) => {
    if (this.disposed) return;
    const p = this.parameters;
    // Select the exterior solver using the position we will actually draw.
    this.camera.setMass(p.massSolar);
    this.input?.update(this.lastFrameTime === undefined ? 0 : this.realDeltaTime);
    // Entering G through the panel must capture the same velocity as the key,
    // before loading a new solver clears the ordinary camera's motion history.
    if (p.scene === 'single' && p.observerMode === -1 && !this.trajectory && !this.suspendedTrajectory) {
      this.prepareTrajectory();
    }
    const key = this.sceneKey();
    const needScene = key !== '' && !this.optional.has(key);
    const needSky = this.pendingSky();
    if (needScene || needSky) {
      this.loop?.pause();
      this.reportStats(time);
      this.sceneLoading ??= (needScene ? this.loadScene(key) : this.loadExtensionBackground(needSky!)).catch(error => {
        if (this.recoverLoad(key,needScene ? undefined : needSky,error)) return;
        if (needScene) {
          // A failed imaginary Hamilton pipeline cannot render as real charge.
          if (p.scene === 'single') {
            this.fail(`Hamilton 管线加载失败，请重新初始化以重试。${String(error)}`);
            return;
          }
          p.scene = 'single';
          this.callbacks.onLoading(`场景加载失败：${String(error)}。可重新选择以重试。`);
          return;
        }
        p.maximalExtension = false;
        this.callbacks.onLoading(`最大延拓星空加载失败：${String(error)}。已关闭最大延拓，可重新开启以重试。`);
      }).finally(() => {
        this.sceneLoading = undefined;
        if (this.disposed) return;
        this.lastFrameTime = undefined;
        this.realDeltaTime = 0;
        this.temporal.reset();
        this.reportStats(performance.now());
        if (!document.hidden) this.loop?.start();
      });
      return;
    }
    // Grid style and Whitehole can change without changing the pipeline.
    if (this.lastGrid !== p.spatialGrid || this.lastExtension !== p.maximalExtension) {
      this.lastExtension = p.maximalExtension;
      this.lastGrid = p.spatialGrid;
      this.temporal.reset();
      this.loop?.resetFps();
      this.lastStatsTime = -Infinity;
    }
    if (this.activeKey !== key) {
      if (p.scene !== 'single' && this.trajectory) {
        this.suspendedTrajectory = this.trajectory;
        this.trajectory = undefined;
        this.callbacks.onCameraMode(this.camera.mode);
      } else if (p.scene === 'single' && this.suspendedTrajectory) {
        this.trajectory = this.suspendedTrajectory;
        this.suspendedTrajectory = undefined;
        this.camera.enterObserverMode();
        this.callbacks.onCameraMode(this.camera.mode);
      }
      this.activeScene?.releasePhases();
      this.activeKey = key;
      this.activeScene = this.optional.get(key);
      this.temporal.reset();
      this.universe.reset();
    }
    this.realDeltaTime = this.capture?.fixedClock?.delta ??
      (this.lastFrameTime === undefined ? 0 : Math.max(0, (time - this.lastFrameTime) / 1000));
    this.deltaTime = Math.min(0.05,this.realDeltaTime);
    this.lastFrameTime = time;
    this.elapsedTime += this.deltaTime;
    this.simulationTime += this.parameters.timeRate*this.realDeltaTime;
    if (p.scene === 'binary') {
      const next = Math.max(-512,Math.min(384,p.binaryTime+p.binarySpeed*p.timeRate*this.realDeltaTime));
      if (this.lastBinaryTime !== next) this.temporal.reset();
      this.lastBinaryTime = next;
      p.binaryTime = next;
    }
    if (p.scene === 'multiple' && (this.lastHoles !== p.holes || this.lastCount !== p.holeCount)) {
      this.temporal.reset();
      this.lastHoles = p.holes;
      this.lastCount = p.holeCount;
    }
    const submitted = this.draw(this.capture?.begin(time,this.device!));
    if (submitted !== false) return submitted;
  };

  private observerPosition(): readonly number[] {
    if (this.parameters.scene === 'single' && this.parameters.observerMode === -1) {
      const t = this.trajectory ?? this.suspendedTrajectory;
      if (t) return t.state;
    }
    return this.camera.position;
  }

  private sceneKey(): string {
    const p = this.parameters;
    const key = optionalKey(p,this.observerPosition());
    if (this.failedSeparated.has(key) || this.missingAntiverse()) {
      return hamiltonKey(p);
    }
    return key;
  }

  private recoverLoad(key: string, sky: 'extended' | 'anti' | undefined, error: unknown): boolean {
    if (this.disposed || (sky ? this.pendingSky() !== sky : this.sceneKey() !== key)) return true;
    if (sky === 'extended' || !key.startsWith('separated')) return false;
    this.recoverSolver(key,sky === 'anti' ? 'anti' : 'load',error);
    this.callbacks.onLoading('WebGPU 运行中');
    return true;
  }

  private recoverSolver(key: string, phase: 'anti' | 'load' | 'encode', error: unknown): void {
    if (phase === 'anti') this.antiverseFailed = true;
    else this.failedSeparated.add(key);
    const p = this.parameters;
    console.error('分离变量管线失败', {
      key, phase, replacement: hamiltonKey(p) || 'rk4', prepass:p.prepass,
      grid:p.spatialGrid, extension:p.maximalExtension, radiation:radiationMask(p),
    },error);
    this.temporal.reset();
    this.loop?.resetFps();
    this.lastStatsTime = -Infinity;
  }

  retrySolver(): void {
    if (this.disposed || this.sceneLoading || !this.solverWarning) return;
    const p = this.parameters;
    const key = optionalKey(p,this.observerPosition());
    const failed = this.failedSeparated.delete(key);
    if (needsAntiverse(p,this.observerPosition())) this.antiverseFailed = false;
    const scene = this.optional.get(key);
    // A failed encoder may still have a cached, unusable pipeline. Rebuild
    // only that variant on explicit retry, including the compute specialization.
    if (scene && (failed || (this.activeScene === scene && scene.prepassWarning(p)))) {
      scene.dispose();
      this.optional.delete(key);
      if (this.activeScene === scene) {
        this.activeScene = undefined;
        this.activeKey = '';
      }
    }
  }

  private async loadScene(key: string): Promise<void> {
    this.callbacks.onLoading('正在准备场景并编译透镜管线…');
    const prepare = async (name: string) => {
      if (!name || this.optional.has(name) || this.failedSeparated.has(name)) return;
      const scene = await OptionalScene.create(name,this.device!,this.uniforms!,this.prepassUniforms!,
        this.background!.layout,this.scene!,sceneSource,this.loading.signal,import.meta.env.BASE_URL);
      if (this.disposed) { scene.dispose(); return; }
      this.optional.set(name,scene);
    };
    const companion = horizonCompanion(this.parameters,key);
    await Promise.all([prepare(key),prepare(companion).catch(error => {
      // Keep the current pipeline usable. A later crossing can retry the other one.
      if (!this.disposed) console.warn('视界另一侧的管线预编译失败',error);
    })]);
    if (!this.disposed) this.callbacks.onLoading('WebGPU 运行中');
  }

  private missingAntiverse(): boolean {
    return this.antiverseFailed && !this.background!.antiverseReady &&
      needsAntiverse(this.parameters,this.observerPosition());
  }

  private pendingSky(): 'extended' | 'anti' | undefined {
    const p = this.parameters;
    if (p.scene === 'single' && p.maximalExtension && !this.background!.extensionReady) return 'extended';
    if (!this.antiverseFailed && !this.background!.antiverseReady && needsAntiverse(p,this.observerPosition())
        && this.sceneKey().startsWith('separated')) return 'anti';
  }

  private async loadExtensionBackground(kind: 'extended' | 'anti'): Promise<void> {
    if (kind === 'anti') {
      this.callbacks.onLoading('正在加载反宇宙星空…');
      await this.background!.ensureAntiverse();
    } else {
      const total = this.background!.antiverseReady ? 24 : 30;
      this.callbacks.onLoading(`正在加载最大延拓星空 · 0 / ${total}`);
      await this.background!.ensureExtension(count => {
        if (!this.disposed) this.callbacks.onLoading(`正在加载最大延拓星空 · ${count} / ${total}`);
      });
    }
    if (!this.disposed) this.callbacks.onLoading('WebGPU 运行中');
  }

  private draw(probe?: FrameProbe): false | void | ((completed: number) => void) {
    this.camera.setMass(this.parameters.massSolar);
    const device = this.device!;
    // NPGS follows window size; macOS disables Retina framebuffer scaling.
    // CSS pixels therefore drive the default output, without multiplying by DPR.
    const requestedWidth = this.parameters.fitWindow ? this.canvas.clientWidth : this.parameters.renderWidth;
    const requestedHeight = this.parameters.fitWindow ? this.canvas.clientHeight : this.parameters.renderHeight;
    const { full: [width,height], half } = renderSize(requestedWidth,requestedHeight,device.limits.maxTextureDimension2D);
    this.halfSize = half;
    const lens = this.parameters.debugView === 3 || this.parameters.debugView === 4;
    const pipeline = !lens ? 'auxiliary' : this.activeScene ? this.activeKey : 'rk4';
    const usePrepass = this.parameters.prepass && lens && !separatedDiagnostic(pipeline);
    const diagnostic = lens ? diagnosticMode(this.parameters) : 0;
    // The same pipeline can serve several unrelated diagnostic images.
    const diagnosticChanged = this.submittedDiagnostic !== diagnostic;
    if (diagnosticChanged) this.temporal.reset();
    const changed = diagnosticChanged || this.submittedPipeline !== pipeline || this.usePrepass !== usePrepass ||
      this.canvas.width !== width || this.canvas.height !== height;
    this.usePrepass = usePrepass;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.post!.resize(width, height);
    this.scene!.resize(...half);
    this.postActive = this.parameters.postProcessing && (this.parameters.debugView === 3 || this.parameters.debugView === 4 || this.parameters.debugView === 5);
    this.prepareTrajectory();
    const basis = this.camera.basis();
    const t = this.trajectory;
    if (t) t.acceleration = t.thrust(this.input?.thrustAxes() ?? [0,0,0],basis,this.parameters.observerThrust);
    const bridging = t?.bridgeActive;
    this.temporalFrame = advanceObserverFrame(this.temporal,basis,this.parameters,
      this.realDeltaTime,this.postActive && this.parameters.taa,t);
    if (bridging && !t?.bridgeActive) this.lastStatsTime = -Infinity;
    if (this.parameters.scene === 'single') {
      const { universeSign, universeIndex } = this.parameters;
      this.universe.update(t?.state ?? basis.position,this.parameters,t?.sign,t?.universeOffset);
      if (universeSign !== this.parameters.universeSign || universeIndex !== this.parameters.universeIndex) {
        this.temporalFrame.weight = 1;
      }
    }
    // The observer may just have crossed into a region needing a new sky.
    // Hold the previous image until the next frame's normal loader resolves it.
    if (t && pipeline.startsWith('separated') && this.pendingSky()) return false;
    this.updateUniforms(pipeline);
    // Keep uploads and submission synchronous and ordered on the same queue:
    // frame N reads its uniforms/history before frame N+1 overwrites them.
    this.uniforms!.upload();
    this.prepassUniforms!.upload();

    if (this.capture) {
      this.scene!.probe = this.post!.probe = probe;
      probe?.encoding();
    }
    const encoder = device.createCommandEncoder({ label: 'Fullscreen frame' });
    if (this.activeScene && lens) {
      const target = this.post!.scene.createView();
      const background = this.background!.bindGroup(this.parameters.background);
      try {
        this.activeScene.encode(device,this.scene!,encoder,target,background,this.parameters);
      } catch (error) {
        // Discard only the unfinished encoder. Keep the last presented frame,
        // observer and device alive until the replacement can submit.
        if (!this.activeKey.startsWith('separated') || probe) throw error;
        this.recoverSolver(this.activeKey,'encode',error);
        return false;
      }
    } else this.scene!.encode(encoder,this.post!.scene.createView(),this.uniforms!.bindGroup,this.prepassUniforms!.bindGroup,
      this.background!.bindGroup(this.parameters.background),this.usePrepass,lens,this.parameters.spatialGrid,
      diagnostic !== 0,
      this.parameters.diskEnabled || this.parameters.jetEnabled || this.parameters.denseStarEnabled,this.parameters.maximalExtension,this.parameters.specializeExtension,
      radiationMask(this.parameters),this.parameters.specializeRadiation);
    this.post!.encode(encoder, this.context!.getCurrentTexture().createView(), this.parameters, this.temporalFrame.weight, this.postActive);
    probe?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    // Report what was actually encoded, even if controls change while loading.
    this.submittedPipeline = pipeline;
    this.submittedDiagnostic = diagnostic;
    const p = this.parameters;
    if (lens && p.scene === 'single' && p.separated && !pipeline.startsWith('separated')) {
      const cause = this.missingAntiverse()
        ? '反宇宙星空加载失败' : '分离变量管线失败';
      this.solverWarning = cause+'，已临时切换至 Hamilton + RK4。详情见控制台。';
    } else {
      this.solverWarning = lens && this.activeScene ? this.activeScene.prepassWarning(p) : '';
    }
    if (changed && this.loop) {
      this.loop.resetFps();
      this.lastStatsTime = -Infinity;
    }
    return probe?.submitted(this.submittedPipeline,
      this.usePrepass ? half : null,this.uniforms!.data,this.prepassUniforms!.data,
      this.postActive && this.parameters.taa ? this.temporalFrame.weight : null);
  }

  private reportStats(time: number): void {
    this.lastStatsTime = time;
    const basis = this.camera.basis();
    const t = this.trajectory;
    const data = this.uniforms?.data;
    const sheet = data?.sheetCoefficient ?? 0;
    // At the centre the 3D lens receives -c * scale. The G lens uses
    // view[0].x = -c, so its projection onto the actual U is +c * scale.
    const negativeReception = Boolean(data?.spacelike && data.opticalScale > 0 && (t ? sheet < 0 : sheet > 0));
    const type = !data ? '—' : data.opticalScale === 0 ? '类光极限' : data.spacelike
      ? sheet === 0 ? '类空 · 零能接缝' : '类空 · 分片 ' + (sheet < 0 ? '−' : '+')
      : t?.isPastDirected ? '类时 · 朝向过去' : '类时 · 朝向未来';
    const ray = t?.lookRay(basis);
    const length = ray && Math.hypot(ray[0],ray[1],ray[2]);
    this.callbacks.onStats({
      width: this.canvas.width, height: this.canvas.height,
      prepassWidth: this.halfSize[0], prepassHeight: this.halfSize[1], prepassEnabled: this.usePrepass,
      fps: this.loop?.completedFps ?? null,
      pipeline: this.submittedPipeline,
      solverWarning: this.solverWarning,
      integrator: this.submittedPipeline === 'auxiliary' ? '—'
        : this.submittedPipeline.startsWith('separated') ? '分离变量' : '哈密顿 + RK4',
      temporalWeight: this.postActive && this.parameters.taa ? this.temporalFrame.weight : null,
      observerStatus: this.parameters.scene === 'single' ? (t ? '四维轨迹 · ' + type : type) : '—',
      negativeReception,
      trajectory: t && trajectoryReadout(t,this.parameters),
      time: this.elapsedTime, position: t ? t.state.slice(0,3) as Vec3 : basis.position,
      direction: ray && length ? [ray[0]/length,ray[1]/length,ray[2]/length] : basis.forward,
    });
  }

  private updateUniforms(pipeline?: string): void {
    const camera = this.camera.basis();
    const frame = { width: this.canvas.width, height: this.canvas.height, prepass: this.usePrepass,
      separated: (pipeline ?? this.submittedPipeline).startsWith('separated'),
      cameraVelocity: this.temporal.cameraVelocity(),
      tetrad: this.trajectory?.frame(camera),
      time: this.elapsedTime, simulationTime: this.simulationTime, deltaTime: this.deltaTime, jitter: this.temporalFrame.jitter, postProcessing: this.postActive };
    const data = this.uniforms!.data;
    const wasSpace = data.spacelike;
    const previousSheet = Math.sign(data.sheetCoefficient);
    data.update(frame, this.parameters, camera);
    this.prepassUniforms!.data.copyForPrepass(data, prepassFrame(frame));
    if (pipeline) {
      if (wasSpace !== data.spacelike || (data.spacelike && previousSheet !== Math.sign(data.sheetCoefficient)) ||
          lensChanged(this.lastTetrad,frame.tetrad)) this.temporalFrame.weight = 1;
      this.lastTetrad = frame.tetrad;
    }
  }

  boostObserver(direction: BoostDirection): boolean {
    if (this.disposed || this.parameters.scene !== 'single' || this.parameters.observerMode !== -1) return false;
    this.prepareTrajectory();
    const p = this.parameters;
    const ok = this.trajectory!.boost(p.boostRapidity,direction,this.camera.basis(),p.spin*.5,p.charge*.5);
    if (ok) this.lastTetrad = undefined; // A paused boost can change only the body.
    this.lastStatsTime = -Infinity;
    return ok;
  }

  crossLightCone(): boolean {
    const p = this.parameters;
    if (this.disposed || p.scene !== 'single' || p.observerMode !== -1) return false;
    this.prepareTrajectory();
    const started = this.trajectory!.startCausalBridge(p.spin*.5,p.charge*.5,this.camera.basis());
    if (started) this.camera.cancelMotion();
    this.lastStatsTime = -Infinity;
    return started;
  }

  setSpacelikeView(mode: 0 | 1): boolean {
    const t = this.trajectory;
    if (this.disposed || !t?.usesSpacelikeView || t.bridgeActive) return false;
    this.lastStatsTime = -Infinity;
    return t.setSpacelikeMode(mode);
  }

  resetSpacelikeView(opposite: boolean): void {
    const t = this.trajectory;
    if (this.disposed || !t?.usesSpacelikeView || t.bridgeActive) return;
    t.resetSpacelikeView(opposite ? -t.spacelikeChart : t.spacelikeChart);
    this.lastStatsTime = -Infinity;
  }

  private prepareTrajectory(): void {
    const p = this.parameters;
    if (p.scene !== 'single' || p.observerMode !== -1) {
      if (this.trajectory) {
        this.trajectory = undefined;
        this.lastStatsTime = -Infinity;
        this.callbacks.onCameraMode(this.camera.mode);
      }
      return;
    }
    const sheet = physicalSheet(p);
    if (this.trajectory) {
      if (this.trajectory.extensionEnabled !== p.maximalExtension) this.trajectory.stopped = false;
      if (!p.maximalExtension && this.trajectory.sign < 0) {
        const position = this.trajectory.state.slice(0,3) as Vec3;
        this.trajectory.initialize(position,[0,0,0],p.spin*.5,p.charge*.5,1,p.magneticCharge*.5,p.imaginaryCharge);
      } else {
        if (this.trajectory.sign !== sheet) this.trajectory.stopped = false;
        this.trajectory.setMetric(p.spin*.5,p.charge*.5,p.magneticCharge*.5,p.imaginaryCharge,sheet);
      }
    } else {
      this.trajectory = new ObserverTrajectory();
      this.lastStatsTime = -Infinity;
      const velocity: Vec3 = p.manualVelocity ? [p.velocityX,p.velocityY,p.velocityZ] : this.temporal.cameraVelocity();
      this.trajectory.initialize(this.camera.position,velocity,p.spin*.5,p.charge*.5,
        sheet,p.magneticCharge*.5,p.imaginaryCharge);
      this.camera.enterObserverMode();
      if (this.trajectory.usesSpacelikeView) this.camera.cancelMotion();
      this.callbacks.onCameraMode(this.camera.mode);
    }
    this.trajectory.bridgeBand = p.bridgeBand;
    this.trajectory.extensionEnabled = p.maximalExtension;
  }
}
