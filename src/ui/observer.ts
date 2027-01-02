import type { Parameters } from '../physics/parameters.ts';
import type { BoostDirection } from '../physics/observer-trajectory.ts';
import type { TrajectoryReadout } from '../renderer/observer-frame.ts';

export interface ObserverActions {
  boost?: (direction: BoostDirection) => boolean;
  bridge?: () => boolean;
  lens?: (mode: 0 | 1) => boolean;
  resetView?: (opposite: boolean) => void;
}

export function bindObserver(p: Parameters, actions: ObserverActions, signal: AbortSignal) {
  const element = (id: string) => document.getElementById(id)!;
  const button = (id: string) => element(id) as HTMLButtonElement;
  const mode = element('observer-mode') as HTMLSelectElement;
  const lens = element('spacelike-mode') as HTMLSelectElement;
  const bridge = button('cross-light-cone');
  const progress = element('bridge-progress') as HTMLProgressElement;
  const reset = button('reset-view'), opposite = button('opposite-sheet');
  const message = element('boost-status');
  const boosts = document.querySelectorAll<HTMLButtonElement>('[data-boost]');
  const inputs = (['observerThrust','boostRapidity'] as const).map(key => {
    const input = document.querySelector<HTMLInputElement>(`[data-parameter="${key}"]`)!;
    input.addEventListener('input', () => {
      const value = Math.fround(input.valueAsNumber);
      if (Number.isFinite(value) && (key !== 'observerThrust' || value >= 0)) p[key] = value;
    }, { signal });
    input.addEventListener('blur', () => { input.value = String(p[key]); }, { signal });
    return { input,key };
  });

  const sync = (t?: TrajectoryReadout) => {
    mode.value = p.scene === 'single' ? String(p.observerMode) : '0';
    for (const {input,key} of inputs) {
      if (document.activeElement !== input) input.value = String(p[key]);
    }
    const active = p.scene === 'single' && p.observerMode === -1;
    const crossing = t != null && t.progress !== null;
    element('causal-controls').hidden = !active || !t;
    for (const boost of boosts) {
      boost.disabled = !active || crossing || Boolean(t && (boost.dataset.boost === 'look'
        ? t.seam : Number.isNaN(t.speed) || t.speed === 0));
    }
    if (!active) message.textContent = '';
    if (!active || !t) return;

    const state = crossing ? '正在跨光锥' : t.stopped ? '已停止' : p.timeRate === 0 ? '已暂停' : '运行中';
    const measure = t.space || crossing ? '路径参数' : '固有时';
    element('trajectory-status').textContent = `${state} · ${measure} ${t.path.toFixed(3)} Rs/c`;
    element('speed-label').textContent = t.hasStaticObserver ? '静态参考速度' : '速度参数';
    element('observer-speed').textContent = Number.isNaN(t.speed) ? '未定义'
      : Number.isFinite(t.speed) ? t.speed.toFixed(6) + ' c' : '∞';
    bridge.disabled = !t.canBridge;
    bridge.textContent = t.toSpace ? '跨光锥至类空 · C' : '跨光锥至类时 · C';
    progress.hidden = !crossing;
    progress.value = t.progress ?? 0;
    const lower = 1-p.bridgeBand;
    element('bridge-info').textContent = `需 ${lower.toFixed(3)}c ≤ v ≤ ${(1/lower).toFixed(6)}c。跨越用时 1 秒，其间时空位置和路径参数保持不变。`;

    element('spacelike-controls').hidden = !t.space;
    element('lens-label').textContent = '类空镜头 · ' + (t.seam ? '接缝' : t.sheet < 0 ? '分片 −' : '分片 +');
    lens.disabled = reset.disabled = opposite.disabled = crossing;
    lens.value = String(t.view);
    const hints = [];
    if (t.stopped) hints.push('轨迹已到可追踪范围边界，重置相机可重新出发。');
    if (t.past) hints.push('朝向过去，平动加速时光行差反向，推力方向不变。');
    if (t.viewLimit) hints.push('标架已达极限，请退离接缝再切换镜头。');
    if (t.seam) hints.push('接近零能接缝，定向推力已暂停。');
    if (Number.isNaN(t.speed)) hints.push('静态参考速度未定义，无法沿该方向跨光锥。');
    const hint = element('observer-hint'), text = hints.join(' ');
    if (text !== hint.textContent) hint.textContent = text;
  };

  mode.addEventListener('change', () => {
    const value = Number(mode.value);
    if (value === -1 || value === 0 || value === 1 || value === 2 || value === 3) p.observerMode = value;
    sync();
  }, { signal });
  for (const boost of boosts) boost.addEventListener('click', () => {
    const direction = boost.dataset.boost === 'look' ? 'look' : 'velocity';
    message.textContent = actions.boost?.(direction) ? '已施加瞬时加速。' : '无法沿此方向加速，请检查观者状态和快度。';
  }, { signal });
  bridge.addEventListener('click', () => {
    if (actions.bridge?.()) {
      bridge.disabled = true;
      message.textContent = '';
    } else message.textContent = '暂时无法跨光锥，请检查近光速区间和镜头状态。';
  }, { signal });
  lens.addEventListener('change', () => {
    const next = lens.value === '1' ? 1 : 0;
    if (!actions.lens?.(next)) lens.value = String(1-next);
  }, { signal });
  reset.addEventListener('click', () => actions.resetView?.(false), { signal });
  opposite.addEventListener('click', () => actions.resetView?.(true), { signal });
  sync();
  return sync;
}
