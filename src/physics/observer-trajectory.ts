import type { CameraBasis, Vec3 } from '../camera/camera.ts';
import { radiusLightYears } from '../renderer/temporal.ts';
import { axialRate, kerrPoint, ObserverStep, orthonormalizeBody, type Transport } from './observer-transport.ts';
import { CausalBridge, ObserverLens, centralLookRay, timelikeThrust } from './observer-view.ts';

// FGeodesicCamera, double precision on the CPU.
// Order is X[4], U[4], Ex[4], Ey[4], Ez[4], with coordinates (x,y,z,t).
type Matrix = number[][];
const zeros = (): Matrix => Array.from({ length: 4 }, () => [0,0,0,0]);
const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((sum,v,i) => sum+v*b[i],0);
const changeIndex = (v: readonly number[], g: Matrix): number[] => g.map(row => dot(row,v));
const cross = (a: readonly number[], b: readonly number[]): number[] => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export interface TetradFrame {
  position: number[];
  U: number[];
  e1: number[];
  e2: number[];
  e3: number[];
  outgoing: boolean;
  sign?: number;
  // The causal interface sends body axes separately from the lens.
  view?: number[];
  projection?: number[];
  boostAxis?: number[];
}
export type BoostDirection = 'look' | 'velocity';

// Uncorrected timelike controls, retained for callers without a trajectory.
export function observerAcceleration(axes: Vec3, basis: CameraBasis, thrust: number): Vec3 {
  return timelikeThrust(axes,basis).map(x => x*thrust) as Vec3;
}

export function scrollObserverThrust(thrust: number, notches: number): number {
  const value=Math.fround(Math.fround(thrust)*Math.fround(Math.pow(Math.fround(1.2),Math.fround(notches))));
  return Number.isFinite(value) && value>0 ? value : thrust;
}

function chargeSquare(Q:number, magnetic:number, imaginary:boolean):number {
  return (imaginary ? -1 : 1)*(Q*Q+magnetic*magnetic);
}

export function observerMetric(X: readonly number[], a: number, Q: number, fade=1, sign=1, outgoing=false, imaginary=false, magnetic=0) {
  const Q2=chargeSquare(Q,magnetic,imaginary);
  const {r,sigma,nx,ny,nz}=kerrPoint(X[0],X[1],X[2],a,sign,outgoing);
  const f=(r-Q2)/sigma*fade;
  const lower=[nx,ny,nz,1],upper=[nx,ny,nz,-1];
  const down=zeros(),up=zeros();
  for(let i=0;i<4;i++) for(let j=0;j<4;j++) {
    const eta=i===j?(i===3?-1:1):0;
    down[i][j]=eta+f*lower[i]*lower[j];up[i][j]=eta-f*upper[i]*upper[j];
  }
  return {down,up,r,f,lower,upper,sigma};
}

// Full tensor output for independent numerical checks. The per-step solver
// contracts the connection directly and does not materialise a rank-3 array.
export function observerConnection(X: readonly number[], a: number, Q: number, fade=1, sign=1, outgoing=false, imaginary=false, magnetic=0) {
  const Q2=chargeSquare(Q,magnetic,imaginary);
  const [x,y,z]=X;
  const {r,mu:Y,sigma:S,d,nx,ny,nz}=kerrPoint(x,y,z,a,sign,outgoing);
  const dr=[r*x/S,Y*d/S,r*z/S,0],f=(r-Q2)*fade/S;
  const df=[0,0,0,0],dP=[0,0,0,0],electric=magnetic===0 ? Q : 1,P=-electric*r*fade/S;
  for(let k=0;k<3;k++) {
    const dS=4*r*dr[k]-2*X[k];
    df[k]=(fade*dr[k]-f*dS)/S;
    dP[k]=(-electric*fade*dr[k]-P*dS)/S;
  }
  const dir=outgoing?-1:1,inv=1/d;
  const l=[nx,ny,nz,1],lu=[nx,ny,nz,-1],dl=zeros();
  for(let k=0;k<3;k++) {
    const dinv=-inv*inv*2*r*dr[k];
    dl[k][0]=(dir*x*dr[k]+(k===0?dir*r:0)-(k===2?a:0))*inv+(dir*r*x-a*z)*dinv;
    dl[k][1]=k===0?-dir*Y*x/S:k===1?dir*r*(1-Y*Y)/S:-dir*Y*z/S;
    dl[k][2]=(dir*z*dr[k]+(k===2?dir*r:0)+(k===0?a:0))*inv+(dir*r*z+a*x)*dinv;
  }
  const up=zeros(),F=zeros(),dg=Array.from({length:4},zeros),gamma=Array.from({length:4},zeros);
  for(let i=0;i<4;i++) for(let j=0;j<4;j++) {
    up[i][j]=(i===j?(i===3?-1:1):0)-f*lu[i]*lu[j];
    F[i][j]=(i<3?dP[i]*l[j]+P*dl[i][j]:0)-(j<3?dP[j]*l[i]+P*dl[j][i]:0);
    for(let k=0;k<3;k++) dg[k][i][j]=df[k]*l[i]*l[j]+f*dl[k][i]*l[j]+f*l[i]*dl[k][j];
  }
  for(let k=0;k<4;k++) for(let i=0;i<4;i++) for(let j=0;j<4;j++)
    for(let rho=0;rho<4;rho++) gamma[k][i][j]+=.5*up[k][rho]*(dg[i][rho][j]+dg[j][rho][i]-dg[rho][i][j]);
  if (magnetic!==0) {
    // Hodge dual in (x,y,z,t), det(g) = -1 in Cartesian Kerr-Schild.
    const raised=up.map(row=>up.map(col=>dot(row,changeIndex(col,F))));
    for(const [i,j,k,l] of [[0,1,2,3],[0,2,3,1],[0,3,1,2],[1,2,0,3],[1,3,2,0],[2,3,0,1]]) {
      F[i][j]=Q*F[i][j]+magnetic*raised[k][l];
      F[j][i]=-F[i][j];
    }
  }
  return {gamma,F,up};
}

function transform(X: readonly number[],P: readonly number[],a: number,Q2: number,sign: number,outgoing: boolean) {
  const [x,y,z,t]=X,[px,py,pz,pt]=P,a2=a*a;
  const {r,mu,sigma,d}=kerrPoint(x,y,z,a,sign,outgoing);
  const disc=.25-a2-Q2,delta=(r-.5)**2-disc;
  const grad=[r*x/sigma,d*mu/sigma,r*z/sigma];
  let F=0,g=0;
  if(disc>1e-16) {const k=Math.sqrt(disc),frac=Math.abs(r-(.5+k))/Math.max(Math.abs(r-(.5-k)),1e-16);F=Math.log(Math.max(Math.abs(delta),1e-16))+(.5-Q2)/k*Math.log(Math.max(frac,1e-16));g=a/k*Math.log(Math.max(frac,1e-16));}
  else if(disc< -1e-16) {const k=Math.sqrt(-disc),at=Math.atan((r-.5)/k);F=Math.log(Math.max(Math.abs(delta),1e-16))+2*(.5-Q2)/k*at;g=-2*a/k*Math.atan2(k,r-.5);}
  else {const rm=r-.5,srm=(rm>=0?1:-1)*Math.max(Math.abs(rm),1e-16);F=2*Math.log(Math.max(Math.abs(rm),1e-16))-2*(.5-Q2)/srm;g=-2*a/srm;}
  g+=2*Math.atan2(a,r);
  const K=2*(r-Q2)/delta*(pt+a*(z*px-x*pz)/(r*r+a2)),dir=outgoing?-1:1;
  const angle=-dir*g,c=Math.cos(angle),s=Math.sin(angle),p=[px+dir*grad[0]*K,py+dir*grad[1]*K,pz+dir*grad[2]*K];
  return {X:[x*c+z*s,y,z*c-x*s,t-dir*F],P:[p[2]*s+p[0]*c,p[1],-p[0]*s+p[2]*c,pt]};
}

// ξ = ∂t. Keep ξ unnormalised so the kinematic parameter is defined
// on either side of the static limit. Eliminate U^t near rest.
function staticMotion(g:Matrix,U:number[],norm:number) {
  const energy = -dot(g[3],U);
  let D = energy*energy-g[3][3]*norm;
  if (D<=.5*energy*energy) {
    const V = [U[0],U[1],U[2],0];
    const B = dot(g[3],V);
    D = B*B-g[3][3]*dot(V,changeIndex(V,g));
  }
  const speed = Math.sqrt(D)/Math.abs(energy);
  return {energy,D,speed,hasStaticObserver:g[3][3]<0};
}

function spacelikeAxes(g:Matrix, inverse:Matrix, u:number[]): number[] {
  const {energy,D} = staticMotion(g,u,1);
  let t: number[];
  if (D>0) {
    t = u.map((x,i) => ((i===3 ? 1 : 0)+energy*x)/Math.sqrt(D));
    if (g[3][3]>=0 && t[3]<0) t = t.map(x => -x);
  } else {
    // span(U, ξ) has no timelike direction. Project the hypersurface
    // normal into U⊥ only to construct the optical frame.
    t = u.map((x,i) => (-inverse[3][i]+u[3]*x)/Math.sqrt(u[3]*u[3]-inverse[3][3]));
  }
  const product = (a:number[],b:number[]) => dot(a,changeIndex(b,g));
  const transverse = (right?:number[]) => {
    let largest = -1, best:number[] = [];
    for (let j=0;j<3;j++) {
      const e = [0,0,0,0];
      e[j] = 1;
      const h = product(e,t), l = product(e,u), r = right ? product(e,right) : 0;
      const p = e.map((x,i) => x+h*t[i]-l*u[i]-(right ? r*right[i] : 0));
      const n = product(p,p);
      if (n>largest) { largest=n; best=p; }
    }
    return best.map(x => x/Math.sqrt(largest));
  };
  const right = transverse();
  return [...right,...transverse(right),...t];
}

export class ObserverTrajectory {
  state: number[] = Array(20).fill(0);
  outgoing=false;
  sign=1;
  properTime=0;
  acceleration: Vec3=[0,0,0];
  charge=0;
  private spin=0;
  private imaginary=false;
  private magnetic=0;
  private electric=0;
  stopped=false;
  extensionEnabled=false;

  // sign identifies the radial sheet. The causal signature, KS chart
  // and the lens's viewing sheet are independent of that choice.
  causalSign = -1;
  universeOffset = 0;
  bridgeBand = .01;
  private future = 1;
  private lens = new ObserverLens();
  private bridge?: CausalBridge;
  private unadvanced = 0;
  private integrator = new ObserverStep();

  get bridgeActive(): boolean { return !!this.bridge; }
  get bridgeElapsed(): number { return this.bridge?.elapsed ?? 0; }
  get usesSpacelikeView(): boolean { return this.bridgeElapsed>=.5 ? this.causalSign<0 : this.causalSign>0; }
  get currentCausalSign(): number { return this.bridgeElapsed===.5 ? 0 : this.usesSpacelikeView ? 1 : -1; }
  get isPastDirected(): boolean { return this.currentCausalSign===-1 && this.frameTimeSign()<0; }
  get onSeam(): boolean { return this.usesSpacelikeView && Math.abs(this.lens.sheet)<1e-4; }
  get spacelikeMode(): 0 | 1 { return this.lens.mode; }
  get spacelikeChart(): number { return this.lens.chart; }
  get viewLimit(): boolean { return this.lens.limit; }

  private frameTimeSign(): number {
    return this.bridge?.timeSign(this.future,this.causalSign===1) ?? this.future;
  }

  private body(): Matrix {
    return [4,8,12,16].map(offset => this.state.slice(offset,offset+4));
  }

  lookSpacelike(right:number,up:number): void {
    if (this.usesSpacelikeView && !this.bridge) this.lens.look(right,up);
  }

  rollSpacelike(angle:number): void {
    if (this.usesSpacelikeView && !this.bridge) this.lens.roll(angle);
  }

  setSpacelikeMode(mode:0|1): boolean {
    return !this.bridge && this.lens.setMode(mode);
  }

  resetSpacelikeView(chart:number): void {
    if (!this.bridge) this.lens.reset(chart);
  }

  thrust(axes:Vec3,basis:CameraBasis,thrust:number): Vec3 {
    if (this.bridge) return [0,0,0];
    return this.lens.thrust(axes,basis,this.usesSpacelikeView,this.future).map(v => v*thrust) as Vec3;
  }

  private metric(a:number,Q:number) {
    return observerMetric(this.state,a,Q,1,this.sign,this.outgoing,this.imaginary,this.magnetic);
  }

  localMotion(a:number,Q:number) {
    const U = this.bridge?.tangent(this.body()) ?? this.state.slice(4,8);
    const norm = this.causalSign*(1-2*(this.bridge?.fraction ?? 0));
    return staticMotion(this.metric(a,Q).down,U,norm);
  }

  localSpeed(a:number,Q:number): number { return this.localMotion(a,Q).speed; }

  inBridgeBand(speed:number): boolean {
    const lower = 1-this.bridgeBand;
    return speed>=lower && speed<=1/lower;
  }

  startCausalBridge(a:number,Q:number,basis:CameraBasis): boolean {
    if (this.bridge) return false;
    const g = this.metric(a,Q).down, body = this.body();
    const {energy,D,speed} = staticMotion(g,body[0],this.causalSign);
    if (!this.inBridgeBand(speed)) return false;
    const axis = body.slice(1).map(e => dot(g[3],e));
    const bridge = new CausalBridge(this.usesSpacelikeView,this.future,axis,energy,D);
    if (!bridge.prepare(this.lens,basis,this.usesSpacelikeView,this.future)) return false;
    this.bridge = bridge;
    this.stopped = false;
    this.unadvanced = 0;
    this.acceleration = [0,0,0];
    return true;
  }

  private advanceBridge(bridge:CausalBridge,seconds:number): void {
    if (!(seconds>0)) return;
    bridge.elapsed = Math.min(1,bridge.elapsed+seconds);
    if (bridge.elapsed<1) return;
    this.future = this.frameTimeSign();
    this.state.splice(4,16,...bridge.frame(this.body()).flat());
    this.causalSign = -this.causalSign;
    this.bridge = undefined;
  }

  setCharges(a:number,Q:number,magnetic:number,imaginary:boolean): void {
    this.setMetric(a,Q,magnetic,imaginary,this.sign);
  }

  setMetric(a:number,Q:number,magnetic:number,imaginary:boolean,sign:number): void {
    if (this.spin===a && this.sign===sign && this.electric===Q &&
        this.magnetic===magnetic && this.imaginary===imaginary) return;
    const old = this.metric(this.spin,this.electric);
    const current = observerMetric(this.state,a,Q,1,sign,this.outgoing,imaginary,magnetic);
    // RebindKerrCharge and SetMassSign pass all four axes through the
    // same auxiliary flat frame, including the time orientation.
    for (let off=4;off<20;off+=4) {
      const axis = this.state.slice(off,off+4);
      let scale = .5*old.f*dot(old.lower,axis);
      const flat = axis.map((x,i) => x+scale*old.upper[i]);
      scale = .5*current.f*dot(current.lower,flat);
      for (let i=0;i<4;i++) this.state[off+i] = flat[i]-scale*current.upper[i];
    }
    this.sign = sign;
    this.spin = a;
    this.electric = Q;
    this.magnetic = magnetic;
    this.imaginary = imaginary;
  }

  initialize(position: Vec3,velocity: Vec3,a: number,Q: number,sign: 1 | -1=1,magnetic=0,imaginary=false): void {
    this.causalSign=-1;
    this.bridge=undefined;
    this.lens=new ObserverLens();
    this.future=1;
    this.universeOffset=0;
    this.unadvanced=0;
    this.acceleration=[0,0,0];
    this.spin=a;
    this.electric=Q;
    this.magnetic=magnetic;
    this.imaginary=imaginary;
    this.outgoing=false;this.sign=sign;this.properTime=0;this.stopped=false;
    const pos=position.map(Math.fround),vel=velocity.map(Math.fround);
    const Y=this.state=[...pos,0,...Array(16).fill(0)];
    const {down:g,up:inverse}=this.metric(a,Q);
    const product=(a: number[],b: number[])=>{
      let sum=0;for(let i=0;i<4;i++)for(let j=0;j<4;j++)sum+=g[i][j]*a[i]*b[j];return sum;
    };
    let v=[...vel,1],square=product(v,v);
    if (square>1e-8) {
      this.causalSign=1;
      const u=v.map(x=>x/Math.sqrt(square));
      Y.splice(4,16,...u,...spacelikeAxes(g,inverse,u));
      this.orthonormalize(a,Q);
      return;
    }
    if(square>=-1e-6) {
      v=g[3][3]<-1e-6?[0,0,0,1]:[-pos[0]*.1,-pos[1]*.1,-pos[2]*.1,1];square=product(v,v);
      if(square>=0) {
        const {upper,f}=this.metric(a,Q);
        v=upper.map((x,i)=>(i===3?1:0)-.5*f*x);
        square=-1;
      }
    }
    const ut=1/Math.sqrt(-square);
    const U=v.map(x=>x*ut);
    Y.splice(4,4,...U);
    const ud=changeIndex(U,g);
    // GLM's initialization reference axes are float32; integration is double.
    const f=Math.fround;
    const fnorm=(v:number[])=>{
      const square=f(f(f(v[0]*v[0])+f(v[1]*v[1]))+f(v[2]*v[2]));
      const inverse=f(1/f(Math.sqrt(square)));
      return v.map(x=>f(x*inverse));
    };
    const mr=fnorm(pos).map(x=>-x),up=Math.abs(mr[1])>.999?[1,0,0]:[0,1,0];
    const mp=fnorm(cross(up,mr).map(f)),mt=cross(mp,mr).map(f),axes=[mr,mt,mp],basis:number[][]=[],lower:number[][]=[];
    const project=(e:number[])=>{
      const proj=dot(e,ud);e=e.map((x,i)=>x+proj*U[i]);const down=changeIndex(e,g),n=Math.sqrt(Math.max(1e-9,dot(e,down)));
      return {e:e.map(x=>x/n),down:down.map(x=>x/n)};
    };
    for(let k=0;k<3;k++) {
      let e=[...axes[k],0];
      if(k>0) {const p=dot(e,ud);e=e.map((x,i)=>x+p*U[i]);for(let j=0;j<k;j++){const d=dot(e,lower[j]);e=e.map((x,i)=>x-d*basis[j][i]);}}
      const normalized=project(e);basis.push(normalized.e);lower.push(normalized.down);
    }
    for(let k=0;k<3;k++) for(let i=0;i<4;i++) Y[8+4*k+i]=mr[k]*basis[0][i]+mt[k]*basis[1][i]+mp[k]*basis[2][i];
    this.orthonormalize(a,Q);
  }

  orthonormalize(a:number,Q:number): void {
    const Y=this.state,g=observerMetric(Y,a,Q,1,this.sign,this.outgoing,this.imaginary,this.magnetic).down;
    const product=(o1:number,o2:number)=>{
      let sum=0;for(let i=0;i<4;i++)for(let j=0;j<4;j++)sum+=g[i][j]*Y[o1+i]*Y[o2+j];return sum;
    };
    orthonormalizeBody(Y,this.causalSign,true,product);
  }

  boost(rapidity:number,direction:BoostDirection,basis:CameraBasis,a:number,Q:number): boolean {
    if (this.bridge || !Number.isFinite(rapidity)) return false;
    const g = this.metric(a,Q).down, b = this.body(), s = this.causalSign;
    const product = (v:number[],w:number[]) => dot(v,changeIndex(w,g));
    let E:number[], q:number;
    if (direction==='look') {
      if (this.onSeam) return false;
      const axes = this.thrust([0,0,1],basis,1);
      E = b[0].map((_,i) => axes.reduce((v,x,j) => v+x*b[j+1][i],0));
      q = product(E,E);
    } else {
      const {energy,D} = staticMotion(g,b[0],s);
      if (!(D>0)) return false;
      E = b[0].map((x,i) => (energy*x+(i===3 ? s : 0))/Math.sqrt(D));
      q = -s;
    }
    const w2 = s*q, z = w2*rapidity*rapidity;
    let S:number, C:number;
    if (Math.abs(z)<1e-8) {
      S = rapidity*(1-z/6+z*z/120);
      C = rapidity*rapidity*(.5-z/24+z*z/720);
    } else {
      const w = Math.sqrt(Math.abs(w2)), r = w*rapidity;
      S = (w2>0 ? Math.sin(r) : Math.sinh(r))/w;
      C = 2*(w2>0 ? Math.sin(r/2) : Math.sinh(r/2))**2/Math.abs(w2);
    }
    const next = b[0].map((x,i) => (1-w2*C)*x+S*E[i]);
    for (let j=1;j<4;j++) {
      const k=s*product(b[j],E);
      next.push(...b[j].map((x,i) => x-k*(S*b[0][i]+C*E[i])));
    }
    this.state.splice(4,16,...next);
    this.orthonormalize(a,Q);
    const u = this.state.slice(4,8);
    if (!this.state.every(Number.isFinite) || s*product(u,u)<=0) {
      this.state.splice(4,16,...b.flat());
      return false;
    }
    return true;
  }

  switchCoordinates(a:number,Q:number): void {
    const Y=this.state, g=this.metric(a,Q), q2=chargeSquare(Q,this.magnetic,this.imaginary);
    if ((g.r-.5)**2===.25-a*a-q2) return;
    const convert=(off:number) => {
      const p=changeIndex(Y.slice(off,off+4),g.down);
      return transform(Y,p,a,q2,this.sign,this.outgoing);
    };
    // Compare the tangent first. Transform the three remaining axes only
    // when committing to the other KS chart.
    const {X,P}=convert(4);
    const inverse=observerMetric(X,a,Q,1,this.sign,!this.outgoing,this.imaginary,this.magnetic).up;
    const U=changeIndex(P,inverse);
    const magnitude=(v:number[]) => v.reduce((sum,x)=>sum+Math.abs(x),0);
    if (!(magnitude(Y.slice(4,8))>2*magnitude(U))) return;
    const next=[...X,...U];
    for (let off=8;off<20;off+=4) next.push(...changeIndex(convert(off).P,inverse));
    this.integrator.switchChart(this.transport(a,Q),Y,next);
    this.state=next;
    this.outgoing=!this.outgoing;
  }

  private transport(a:number,Q:number): Transport {
    return {
      spin:a, q2:chargeSquare(Q,this.magnetic,this.imaginary),
      electric:Q, magnetic:this.magnetic, charge:this.imaginary ? -this.charge : this.charge,
      acceleration:this.acceleration, causalSign:this.causalSign, sign:this.sign,
      outgoing:this.outgoing, future:this.future,
    };
  }

  private integrate(c:Transport,dt:number,axial:boolean): boolean {
    const next=this.integrator.integrate(c,this.state,dt,axial);
    if (!next) return false;
    if (!this.extensionEnabled && next.sheet<0) {
      this.stopped=true;
      return false;
    }
    this.state=next.state;
    this.sign=next.sheet;
    this.universeOffset+=next.offset;
    return true;
  }

  step(dt:number,a:number,Q:number): void {
    if (this.bridge) return;
    this.switchCoordinates(a,Q);
    this.integrate(this.transport(a,Q),dt,!!axialRate(this.state,a,Math.hypot(this.state[0],this.state[2])));
  }

  advance(seconds:number,timeRate:number,mass:number,a:number,Q:number): void {
    this.universeOffset=0;
    if (this.bridge) {
      // One real second at the same event. No proper time debt, even
      // for a paused/reversed simulation or on the final bridge frame.
      this.advanceBridge(this.bridge,seconds);
      return;
    }
    if(this.stopped || seconds*timeRate===0)return;
    const dt=seconds*timeRate*299792458/radiusLightYears(mass)/9460730472580800+this.unadvanced,dir=dt>=0?1:-1;
    let remaining=Math.abs(dt);
    this.unadvanced=0;
    for(let count=0;remaining>1e-9 && count<1500;count++) {
      this.switchCoordinates(a,Q);
      const Y=this.state;
      const rho=Math.hypot(Y[0],Y[2]), axial=axialRate(Y,a,rho);
      const R=Math.max(1e-6,Math.hypot(rho-Math.abs(a),Y[1]));
      const scaled=Math.max(R/2,1), gravity=.005*scaled*Math.sqrt(scaled);
      const kinematic=axial
        ? Math.min(1.5/axial.rate,.05*Math.min(rho,R)/Math.max(1e-6,axial.speed))
        : .05*R/Math.max(1e-6,Math.hypot(Y[4],Y[5],Y[6]));
      let step=Math.min(remaining,5,gravity,kinematic);
      const c=this.transport(a,Q);
      while (!this.integrate(c,step*dir,!!axial)) {
        step*=.5;
        if (this.stopped || step<1e-10) {
          this.stopped=true;
          return;
        }
      }
      this.properTime+=step*dir;remaining-=step;
    }
    if (!this.stopped) this.unadvanced=remaining*dir;
  }

  lookRay(basis:CameraBasis): number[] {
    const space=this.usesSpacelikeView;
    const view=this.lens.view(basis,space,this.frameTimeSign());
    const body=this.body();
    return centralLookRay(this.bridge?.frame(body) ?? body,view,space,this.bridge);
  }

  frame(basis:CameraBasis): TetradFrame {
    const space = this.usesSpacelikeView, time = this.frameTimeSign();
    const body = this.body();
    const metric = this.metric(this.spin,this.electric);
    const u = body[0], norm = dot(u,changeIndex(u,metric.down));
    const roundoff = 16*Number.EPSILON*dot(u,u)*(1+2*Math.abs(metric.f));
    if (norm*this.causalSign>0 && Math.abs(norm-this.causalSign)>roundoff) {
      body[0] = u.map(x => x/Math.sqrt(Math.abs(norm)));
    }
    const [U,e1,e2,e3] = this.bridge?.frame(body) ?? body;
    const view = this.lens.view(basis,space,time);
    return {
      position:this.state.slice(0,4), U,e1,e2,e3, outgoing:this.outgoing, sign:this.sign,
      view:view.flat(), boostAxis:this.bridge?.axis ?? [0,0,0,0],
      projection:[Number(space),space ? -view[0][0] : time,this.bridge?.scale ?? 1,space ? 1 : -1],
    };
  }
}
