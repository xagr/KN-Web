import type { Parameters } from '../physics/parameters.ts';

// Explain the controls only. The renderer owns the actual solver selection,
// including exterior/transport transitions and asynchronous load failures.
export function traceAvailability(p: Parameters) {
  const lens = p.debugView === 3 || p.debugView === 4;
  let reason = '';
  if (!lens) reason = '当前预览不追踪光线';
  else if (p.scene !== 'single') reason = '多洞使用独立的联合场 RK4 管线';
  return { lens, reason };
}
