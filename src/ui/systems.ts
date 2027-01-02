import type { Parameters } from '../physics/parameters.ts';
import { editHole, type Hole } from '../physics/multiple.ts';

export function bindSystems(p: Parameters, signal: AbortSignal, reset?: () => void): () => void {
  const field = (id: string) => document.querySelector<HTMLInputElement>('#'+id)!;
  const scene = document.querySelector<HTMLSelectElement>('#scene')!;
  const count = document.querySelector<HTMLSelectElement>('#hole-count')!;
  const index = document.querySelector<HTMLSelectElement>('#hole-index')!;
  const inputs = Array.from(document.querySelectorAll<HTMLInputElement>('[data-hole]'));
  const selected = () => Number(index.value);
  const showMember = () => {
    for (const input of inputs) input.value = String(p.holes[selected()][input.dataset.hole as keyof Hole]);
  };
  const showCount = () => {
    const current = Math.min(selected(),p.holeCount-1);
    count.value = String(p.holeCount);
    for (const option of document.querySelectorAll<HTMLOptionElement>('#hole-index option')) {
      option.hidden = option.disabled = Number(option.value)>=p.holeCount;
    }
    index.value = String(current);
    showMember();
  };
  count.addEventListener('change',()=>{ p.holeCount = Number(count.value); showCount(); },{ signal });
  index.addEventListener('change',showMember,{ signal });
  for (const input of inputs) {
    input.addEventListener('input',()=>{
      const i = selected();
      const next = editHole(p.holes[i],input.dataset.hole as keyof Hole,input.valueAsNumber);
      if (next !== p.holes[i]) p.holes = p.holes.map((h,j)=>i===j ? next : h);
    },{ signal });
    input.addEventListener('blur',showMember,{ signal });
  }
  showCount();

  const time = field('binary-time'), speed = field('binary-speed');
  const pause = document.querySelector<HTMLButtonElement>('#binary-pause')!;
  let previousSpeed = p.binarySpeed || 8;
  const showTime = () => {
    if (document.activeElement !== time) time.value = p.binaryTime.toFixed(2);
    if (document.activeElement !== speed) speed.value = String(p.binarySpeed);
    pause.textContent = p.binarySpeed === 0 ? '继续' : '暂停';
  };
  time.addEventListener('input',()=>{
    if (Number.isFinite(time.valueAsNumber)) {
      if (p.binarySpeed) previousSpeed = p.binarySpeed;
      p.binarySpeed = 0;
      p.binaryTime = Math.max(-512,Math.min(384,time.valueAsNumber));
      showTime();
    }
  },{ signal });
  speed.addEventListener('input',()=>{
    if (Number.isFinite(Math.fround(speed.valueAsNumber))) p.binarySpeed = speed.valueAsNumber;
    showTime();
  },{ signal });
  pause.addEventListener('click',()=>{
    if (p.binarySpeed) { previousSpeed = p.binarySpeed; p.binarySpeed = 0; }
    else p.binarySpeed = previousSpeed;
    showTime();
  },{ signal });
  document.querySelector('#binary-reset')!.addEventListener('click',()=>{ p.binaryTime = 0; showTime(); },{ signal });
  document.querySelector('#system-view')!.addEventListener('click',()=>reset?.(),{ signal });

  let last: Parameters['scene'] | undefined;
  let suspendedDiagnostic: 2 | 5 | undefined;
  const sync = () => {
    if (p.scene === 'binary') showTime();
    if (last === p.scene) return;
    scene.value = last = p.scene;
    const single = last === 'single';
    document.querySelector<HTMLElement>('#system-panel')!.hidden = single;
    document.querySelector<HTMLElement>('#binary-panel')!.hidden = last !== 'binary';
    document.querySelector<HTMLElement>('#multiple-panel')!.hidden = last !== 'multiple';
    for (const id of ['emission-controls','extension-controls','dense-star-controls','observer-controls']) {
      document.querySelector<HTMLElement>('#'+id)!.hidden = !single;
    }
    for (const id of ['preset','charge','spin','imaginary-charge','magnetic-charge','observer-mode',
      'manual-velocity','velocity-x','velocity-y','velocity-z','spatial-grid','specialize-extension',
      'specialize-radiation']) document.querySelector<HTMLInputElement | HTMLSelectElement>('#'+id)!.disabled = !single;
    for (const value of [2,5]) {
      document.querySelector<HTMLOptionElement>(`#native-debug option[value="${value}"]`)!.disabled = !single;
    }
    if (!single && (p.nativeDebug === 2 || p.nativeDebug === 5)) {
      suspendedDiagnostic = p.nativeDebug;
      p.nativeDebug = 0;
    } else if (single && suspendedDiagnostic !== undefined) {
      if (p.nativeDebug === 0) p.nativeDebug = suspendedDiagnostic;
      suspendedDiagnostic = undefined;
    }
    field('native-debug').value = String(p.nativeDebug);
  };
  scene.addEventListener('change',()=>{
    p.scene = scene.value as Parameters['scene'];
    sync();
  },{ signal });
  sync();
  return sync;
}
