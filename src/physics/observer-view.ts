import type { CameraBasis, Vec3 } from '../camera/camera.ts';

// Matrices are column-major. Body coefficients are (U, Ex, Ey, Ez),
// unlike the (x, y, z, ct) components of the transported axes themselves.
type Columns = number[][];
const triad = (): Columns => [[1,0,0],[0,1,0],[0,0,1]];
const dot = (a:number[], b:number[]) => a.reduce((v,x,i) => v+x*b[i],0);
const normalDot = (a:number[], b:number[]) => a[0]*b[0]+a[1]*b[1]-a[2]*b[2];
const combine = (a:number[], b:number[], x:number, y:number) => a.map((v,i) => x*v+y*b[i]);
function unit(a:number[]) {
  const n = Math.hypot(...a);
  return a.map(v => v/n);
}
const transpose = (m:Columns) => m[0].map((_,i) => m.map(col => col[i]));
const orientation = (basis:CameraBasis) => [basis.right,basis.up,basis.forward];
const transform = (m:Columns, v:number[]) => m[0].map((_,i) => v.reduce((a,x,j) => a+x*m[j][i],0));
const multiply = (m:Columns, b:Columns) => b.map(v => transform(m,v));
const cross = (a:number[],b:number[]) => [
  a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0],
];

export function timelikeThrust(axes:Vec3,basis:CameraBasis): Vec3 {
  const size=Math.hypot(...axes);
  if (!(size>.1)) return [0,0,0];
  return transform(orientation(basis),axes.map(x => x/size)) as Vec3;
}

function cleanCompact([r,v,d]: Columns): Columns {
  d = unit(d);
  r = unit(combine(r,d,1,-dot(r,d)));
  v = unit(combine(combine(v,d,1,-dot(v,d)),r,1,-dot(v,r)));
  return [r,v,d];
}

// FGeodesicCamera::CleanLorentz. Keep the last resolvable orientation on
// failure, so that moving back from the finite-chart edge remains possible.
function cleanLorentz(j:Columns): boolean {
  if (j.some(col => col.some(x => !(Math.abs(x)<=128)))) return false;
  let n = -normalDot(j[2],j[2]);
  if (!(n>0)) return false;
  j[2] = j[2].map(x => x/Math.sqrt(n));
  for (let i=0;i<2;i++) {
    let v = combine(j[i],j[2],1,normalDot(j[i],j[2]));
    if (i===1) v = combine(v,j[0],1,-normalDot(v,j[0]));
    n = normalDot(v,v);
    if (!(n>0)) return false;
    j[i] = v.map(x => x/Math.sqrt(n));
  }
  return true;
}

export class ObserverLens {
  private compact = triad();
  private lorentz = triad();
  private correction = triad();
  mode: 0 | 1 = 0;
  chart = 1;
  limit = false;

  reset(chart:number): void {
    this.chart = chart<0 ? -1 : 1;
    this.compact = triad();
    this.compact[2][2] = this.chart;
    this.lorentz = triad();
    this.limit = false;
  }

  get sheet(): number {
    const c = this.mode===0 ? this.compact[2][2] : this.chart/this.lorentz[2][2];
    return Math.abs(c)<=2e-14 ? 0 : c;
  }

  // Keep the common optical scale on all four columns. At c=0 the
  // transverse terms collapse to a single null direction without division.
  private spaceView(future:number): Columns {
    const c = this.sheet;
    if (this.mode===1) {
      const k = 1/this.lorentz[2][2];
      return [[-c,0,0,0], ...this.lorentz.map(([x,y,z]) => [0,k*x,k*y,future*k*z])];
    }
    const [dx,dy] = this.compact[2], s = Math.sign(c) || this.chart;
    const axis = ([x,y,z]: number[]) => [0,Math.abs(c)*x-s*z*dx,Math.abs(c)*y-s*z*dy,future*s*z];
    return [[-c,0,0,0], axis(this.compact[0]),axis(this.compact[1]),[0,-dx,-dy,future]];
  }

  view(basis:CameraBasis, space:boolean, future:number): Columns {
    if (space) return this.spaceView(future);
    const axes = multiply(this.correction,orientation(basis));
    return [[future,0,0,0],...axes.map(axis => [0,...axis])];
  }

  thrust(axes:Vec3, basis:CameraBasis, space:boolean, future:number): Vec3 {
    if (!space) return transform(this.correction,timelikeThrust(axes,basis)) as Vec3;
    const k = Math.abs(this.sheet);
    if (k<1e-4 || Math.hypot(...axes)<=.1) return [0,0,0];
    // Web reports W-S in z. The spacelike screen requests S-W along H.
    const v = transform(this.spaceView(future),[0,axes[0],axes[1],-axes[2]]);
    return v.slice(1).map(x => x/k) as Vec3;
  }

  setMode(mode:0 | 1): boolean {
    if (mode===this.mode) return true;
    if (mode===1) {
      const c = this.sheet;
      if (Math.abs(c)<1/128) { this.limit=true; return false; }
      const j = this.spaceView(1).slice(1).map(axis => axis.slice(1).map(x => x/Math.abs(c)));
      if (!cleanLorentz(j)) { this.limit=true; return false; }
      this.lorentz = j;
      this.chart = Math.sign(c);
    } else {
      const [r,v,[x,y,gamma]] = this.lorentz;
      const dx = -x/gamma, dy = -y/gamma, c = this.chart/gamma;
      const axis = ([a,b,h]: number[]) => [a+h*dx,b+h*dy,c*h];
      this.compact = cleanCompact([axis(r),axis(v),[dx,dy,c]]);
    }
    this.mode = mode;
    this.limit = false;
    return true;
  }

  look(right:number,up:number): void {
    const steps = Math.max(1,Math.ceil(Math.hypot(right,up)/.06));
    if (!(steps<=3000)) { this.limit=true; return; }
    this.limit = false;
    right /= steps;
    up /= steps;
    for (let i=0;i<steps;i++) {
      if (this.mode===0) {
        const [r,v,f] = this.compact;
        const cr=Math.cos(right), sr=Math.sin(right), cu=Math.cos(up), su=Math.sin(up);
        const d = combine(r,f,sr,cr);
        this.compact = cleanCompact([combine(r,f,cr,-sr),combine(v,d,cu,-su),combine(v,d,su,cu)]);
        if (this.sheet!==0) this.chart = Math.sign(this.sheet);
      } else {
        const a = Math.hypot(right,up);
        if (a===0) return;
        const [r,v,h] = this.lorentz;
        const d = combine(r,v,right/a,up/a), c = Math.cosh(a), s = Math.sinh(a);
        const delta = combine(d,h,c-1,-s);
        const next = [combine(r,delta,1,right/a),combine(v,delta,1,up/a),combine(h,d,c,-s)];
        if (!cleanLorentz(next)) { this.limit=true; return; }
        this.lorentz = next;
      }
    }
  }

  roll(angle:number): void {
    const j = this.mode===0 ? this.compact : this.lorentz;
    const [r,v] = j, c=Math.cos(angle), s=Math.sin(angle);
    j[0] = combine(r,v,c,s);
    j[1] = combine(v,r,c,-s);
  }

  // Preserve the same directed centre ray and roll on either side. The
  // inverse of the transition is η_target Mᵀ η_source for these signatures.
  prepareBridge(end:Columns,basis:CameraBasis,space:boolean,future:number): boolean {
    const inverse = transpose(end);
    const oldTime = space ? 3 : 0, t = 3-oldTime;
    inverse[oldTime] = inverse[oldTime].map(x => -x);
    for (const col of inverse) col[t] *= -1;
    const view = this.view(basis,space,future);
    const p = transform(inverse,combine(view[0],view[3],1,space ? 1 : -1));
    if (Math.abs(p[t])<1e-12) return false;
    const xyz = (v:number[]) => [v[1],v[2],v[oldTime]];
    const target = triad();
    for (let j=0;j<2;j++) {
      const [x,y,z] = this.compact[j];
      const screen = space && this.mode===0 ? [z,x,y,0] : view[j+1];
      const e = transform(inverse,screen);
      target[j] = unit(xyz(combine(e,p,1,-e[t]/p[t])));
    }
    target[2] = xyz(p).map(x => -x/Math.abs(p[t]));
    const axes = cleanCompact(target);
    if (space) this.correction = multiply(axes,transpose(orientation(basis)));
    else {
      const candidate = new ObserverLens();
      candidate.compact = axes;
      candidate.chart = axes[2][2]<0 ? -1 : 1;
      if (!candidate.setMode(this.mode)) { this.limit=true; return false; }
      this.compact = axes;
      this.chart = candidate.chart;
      this.lorentz = candidate.lorentz;
    }
    this.limit = false;
    return true;
  }
}

// Mirror across the local light cone in span(U, ∂t). The transition
// is expressed entirely in the body, avoiding differences of large boosts.
export class CausalBridge {
  elapsed = 0;
  private end: Columns;

  constructor(space:boolean,future:number,axis:number[],energy:number,D:number) {
    const s = energy<0 ? -1 : 1;
    if (space) {
      const x=s*axis[0]/Math.sqrt(D), y=s*axis[1]/Math.sqrt(D), gamma=Math.hypot(1,x,y);
      const t = -s*axis[2]<0 ? -1 : 1;
      const xy = x*y/(1+gamma);
      this.end = [[0,x,y,t*gamma],[0,1+x*x/(1+gamma),xy,t*x],[0,xy,1+y*y/(1+gamma),t*y],[-1,0,0,0]];
    } else {
      const f = unit(axis).map(x => -s*x);
      let r = combine([1,0,0],f,1,-f[0]);
      if (Math.hypot(...r)<1e-6) r = combine([0,1,0],f,1,-f[1]);
      r = unit(r);
      this.end = [[0,...f],[0,...r],[0,...cross(f,r)],[future,0,0,0]];
    }
  }

  prepare(lens:ObserverLens,basis:CameraBasis,space:boolean,future:number): boolean {
    return lens.prepareBridge(this.end,basis,space,future);
  }

  get fraction(): number {
    const t = this.elapsed;
    return t*t*(3-2*t);
  }
  get scale(): number {
    const f = this.fraction;
    return Math.sqrt(Math.abs(1-2*f))/Math.max(f,1-f);
  }
  get axis(): number[] {
    return this.elapsed<.5 ? this.end[0].slice() : [0,0,0,this.end[3][0]];
  }
  timeSign(future:number,space:boolean): number {
    if (this.elapsed<.5) return future;
    return future*Math.sign(space ? this.end[0][3] : this.end[3][0]);
  }
  tangent(body:Columns): number[] {
    const f = this.fraction;
    return transform(body,combine([1,0,0,0],this.end[0],1-f,f));
  }
  frame(body:Columns): Columns {
    return this.elapsed<.5 ? body : multiply(body,this.end);
  }
}

// The central direction readout uses the same scaled boost as the GPU.
export function centralLookRay(body:Columns,view:Columns,space:boolean,bridge?:CausalBridge): number[] {
  const p = combine(view[0],view[3],1,space ? 1 : -1);
  if (!bridge) return transform(body,p).map(x => -x);
  const axis = bridge.axis, u = [1,0,0,0], scale = bridge.scale;
  if (scale===0) {
    const future = space ? view[3][3]*Math.sign(axis[3]) : view[0][0];
    return transform(body,combine(u,axis,-future,-future));
  }
  const f=bridge.fraction, beta=Math.min(f,1-f)/Math.max(f,1-f);
  const along = (space ? -1 : 1)*(p[1]*axis[1]+p[2]*axis[2])+p[3]*axis[3];
  const q = combine(p,axis,scale,p[0]*beta+(1-scale)*along);
  q[0] = p[0]+beta*along;
  return transform(body,q).map(x => -x);
}
