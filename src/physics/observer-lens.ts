import { kerrPoint } from './observer-transport.ts';
import { physicalSheet } from './universe-state.ts';
import type { CameraBasis } from '../camera/camera.ts';
import type { TetradFrame } from './observer-trajectory.ts';
import type { Parameters } from './parameters.ts';

const dot3 = (a: readonly number[], b: readonly number[]) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];

// Same radial coordinate, fade and derivative as RadialFadeAt / GravityFadeAt.
// Evaluate the frame once per camera, before reducing its null weights to f32.
function cameraFade(p: Parameters, separated: boolean, distance: number) {
  if (distance <= 100) return [1,0];
  let boundary = 501;
  if (separated) {
    if (p.diskEnabled) boundary = Math.max(boundary,p.diskOuterRadius+1);
    if (p.jetEnabled) boundary = Math.max(boundary,30*p.diskInnerRadius+1);
    if (p.denseStarEnabled) boundary = Math.max(boundary,Math.abs(p.denseStarRadius)+1);
  } else {
    boundary = Math.max(boundary,p.spin*2);
    if (p.maximalExtension || p.diskEnabled || p.jetEnabled || p.denseStarEnabled) {
      boundary = Math.max(boundary,p.diskOuterRadius+1);
    }
  }
  if (distance >= boundary) return [0,0];
  const width = boundary-100, u = (distance-100)/width, v = (boundary-distance)/width;
  if (!separated) return [v*v*(3-2*v),0];
  const u2 = u*u, v2 = v*v;
  const tail = v2*v2+7*u*v2*v+13.277911376015*u2*v2+22.129852293358*u2*u*v+2.523722642619*u2*u2;
  const slope = -u*v2*(15.444177247971*v2*v+78.424518602954*u2*v+7.571167927858*u2*u)/width;
  return [v2*v*tail,slope];
}

// CameraArgs, after the original four body axes. The optical sheet is a
// property of the lens, independent of the KS chart and the signed radius.
export function packObserverLens(out: Float32Array, p: Parameters, basis: CameraBasis,
                                 t: TetradFrame | undefined, q2: number, separated: boolean) {
  const [x,y,z] = t?.position ?? basis.position;
  const a = p.spin/2;
  const side = p.maximalExtension ? t?.sign ?? physicalSheet(p) : 1;
  const {r,mu,sigma,d:rr,nx,ny,nz} = kerrPoint(x,y,z,a,side,t?.outgoing ?? false);
  if (sigma === 0) return; // ring singularity
  const nullAxis = [nx,ny,nz];
  const [fade,slope] = cameraFade(p,separated,separated ? Math.abs(r) : Math.hypot(x,y,z));
  const physicalF = (r-q2)/sigma, f = physicalF*fade;
  out[86] = physicalF-f;
  out[87] = r-0.5;

  if (t) {
    if (t.view && t.projection) {
      out.set(t.view,36);
      out.set(t.projection,52);
      if (t.boostAxis) out.set(t.boostAxis,56);
    } else {
      // Basic external tetrad: column four is the actual U. For a spacelike
      // U the third axis is future timelike H and the central energy is -1.
      const norm = dot3(t.U,t.U)-t.U[3]**2+physicalF*(dot3(t.U,nullAxis)+t.U[3])**2;
      const space = norm > 0;
      out.set([space ? 1 : 0,1,1,space ? 1 : -1],52);
      out.set([1,0,0,0, 0,space ? 1 : -1,0,0, 0,0,space ? 1 : -1,0, 0,0,0,1],36);
    }
    // BuildKerrRayFrame: subtract the large radial component in double.
    const axes = [t.U,t.e1,t.e2,t.e3];
    if (!separated || Math.abs(r) >= 100 || !axes.some(k=>k.some(v=>Math.abs(v)>=16))) return;
    const radius = Math.sqrt(rr), n = [x/radius,mu,z/radius];
    const grad = [r*x/sigma,rr*mu/sigma,r*z/sigma];
    for (let i=0;i<4;i++) {
      const k = axes[i], shift = physicalF*(dot3(nullAxis,k)+k[3]);
      const w = nullAxis.map((l,j)=>(k[j]+shift*l)*(j===1 ? r : radius));
      const along = dot3(n,w);
      out.set([...w.map((v,j)=>v-along*n[j]),k[3]-shift],60+4*i);
      out[76+i] = dot3(grad,k);
    }
    out[55] *= 3;
    return;
  }

  if (p.observerMode === 1) {
    out.set([0,1,1,-1],52);
    return;
  }
  const v = [out[16],out[17],out[18]].map(c=>p.observerMode===0 ? 0 : p.observerMode===3 ? -c : c);
  if (!v.every(Number.isFinite)) return;
  let axis: number[], square: number, scale: number, plus: number, minus: number;
  const stationary = v.every(c=>c===0);
  if (stationary) {
    axis = nullAxis;
    square = f-1;
    plus = 2/(1+Math.abs(square));
    minus = Math.abs(square)*plus;
    scale = Math.sqrt(Math.abs(square))*plus;
  } else {
    if (slope !== 0) {
      const radial = [r*x/rr,mu,r*z/rr], delta = 0.5*Math.sign(r)*slope*dot3(radial,v)/dot3(radial,radial);
      for (let j=0;j<3;j++) v[j] += delta*radial[j];
    }
    const projection = 1+dot3(nullAxis,v);
    const correction = 0.5*f*projection;
    // Subtract unity from the largest square first to retain transverse
    // components at the light cone, even for v=(1,epsilon,0).
    const squares = v.map(c=>c*c).sort((a,b)=>b-a);
    square = squares[0]-1+f*projection*projection+squares[1]+squares[2];
    const local = v.map((c,j)=>c+correction*nullAxis[j]);
    let time = 1-correction;
    const flip = square <= 0 && time < 0;
    if (flip) time = -time;
    const s = Math.hypot(...local), m = Math.max(s,Math.abs(time));
    axis = local.map(c=>s===0 ? 0 : (flip ? -c : c)/s);
    scale = Math.sqrt(Math.abs(square))/m;
    const large = (s+Math.abs(time))/m, small = scale*scale/large;
    plus = time < 0 ? small : large;
    minus = time < 0 ? large : small;
  }
  const c = -dot3(basis.forward,axis);
  out.set([Number(square>0),Math.abs(c)<=2e-14 ? 0 : c,scale,square>0 ? 1 : -1],52);
  out.set([...axis,Number(stationary)],80);
  out.set([plus,minus],84);
}
