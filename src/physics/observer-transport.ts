// Single-hole FGeodesicCamera transport, in units of Rs and Rs/c.
// Body axes are contravariant in KS. Only U is lowered for the Gauss solve.
export interface Transport {
  spin: number;
  q2: number;
  electric: number;
  magnetic: number;
  charge: number;
  acceleration: number[];
  causalSign: number;
  sign: number;
  outgoing: boolean;
  future: number;
}

export function kerrPoint(x:number,y:number,z:number,a:number,sign:number,outgoing:boolean) {
  const a2=a*a, b=x*x+y*y+z*z-a2, sigma=Math.sqrt(b*b+4*a2*y*y);
  const mu=b<0 ? sign*(y<0?-1:1)*Math.sqrt(.5*(sigma-b)/a2) : y/(sign*Math.sqrt(.5*(sigma+b)));
  const r=b<0 ? y/mu : sign*Math.sqrt(.5*(sigma+b));
  const d=r*r+a2, dir=outgoing ? -1 : 1;
  return {r,mu,sigma,d,nx:(dir*r*x-a*z)/d,ny:dir*mu,nz:(dir*r*z+a*x)/d};
}

type Point = ReturnType<typeof kerrPoint>;

function intermediateSign(start:number[],current:number[],sign:number,a:number,axial=false): number {
  if ((start[1]<0)!==(current[1]<0)) {
    const t=start[1]/(start[1]-current[1]);
    const x=start[0]+t*(current[0]-start[0]), z=axial ? 0 : start[2]+t*(current[2]-start[2]);
    if (x*x+z*z<a*a) return -sign;
  }
  return sign;
}

function axisProduct(a:number[],i:number,b:number[],j:number) {
  return a[i]*b[j]+a[i+1]*b[j+1]+a[i+2]*b[j+2]+a[i+3]*b[j+3];
}

export function orthonormalizeBody(y:number[],s:number,normalizeU:boolean,product:(i:number,j:number)=>number) {
  const normalize = (off:number) => {
    const scale = 1/Math.sqrt(Math.abs(product(off,off)));
    for (let i=0;i<4;i++) y[off+i]*=scale;
  };
  if (normalizeU) normalize(4);
  // U⊥ has signature ++− for a spacelike U. Normalise H before Ex,Ey.
  const order = s===1 ? [4,16,8,12] : [4,8,12,16];
  for (let k=1;k<4;k++) {
    const off=order[k];
    for (let j=0;j<k;j++) {
      const b=order[j], p=product(off,b)/product(b,b);
      for (let i=0;i<4;i++) y[off+i]-=p*y[b+i];
    }
    normalize(off);
  }
}

function projection(p:Point,y:number[],i:number): number {
  return p.nx*y[i]+p.ny*y[i+1]+p.nz*y[i+2]+y[i+3];
}

function momentumNorm(p:Point,y:number[],q2:number) {
  const l=p.nx*y[4]+p.ny*y[5]+p.nz*y[6]-y[7];
  const shift=(p.r-q2)/p.sigma*l*l, spatial=y[4]*y[4]+y[5]*y[5]+y[6]*y[6];
  return {norm:spatial-y[7]*y[7]-shift, scale:spatial+y[7]*y[7]+Math.abs(shift)};
}

// Contract Γ(U,E) analytically using the expansion and curl of the KS
// principal null vector. Gauss stages do not assume orthonormal inputs.
function kerrRate(c:Transport,y:number[],sheet:number,out:number[]) {
  const {spin:a,q2,charge,acceleration,outgoing,causalSign:s}=c;
  const {r,d,mu,sigma,nx,ny,nz}=kerrPoint(y[0],y[1],y[2],a,sheet,outgoing);
  const inv=1/sigma, f=(r-q2)*inv;
  const rx=r*y[0]*inv, ry=d*mu*inv, rz=r*y[2]*inv;
  const sx=4*r*rx-2*y[0], sy=4*r*ry-2*y[1], sz=4*r*rz-2*y[2];
  const fx=(rx-f*sx)*inv, fy=(ry-f*sy)*inv, fz=(rz-f*sz)*inv;
  const px=y[4], py=y[5], pz=y[6], pt=y[7];
  const along=nx*px+ny*py+nz*pz, l=along-pt;
  const ux=px-f*l*nx, uy=py-f*l*ny, uz=pz-f*l*nz, ut=f*l-pt;
  out[0]=ux; out[1]=uy; out[2]=uz; out[3]=ut;

  const expansion=(outgoing ? -r : r)*inv, curl=-2*a*ny*inv;
  const bx=expansion*(px-along*nx), by=expansion*(py-along*ny), bz=expansion*(pz-along*nz);
  const cx=curl*(ny*pz-nz*py), cy=curl*(nz*px-nx*pz), cz=curl*(nx*py-ny*px);
  let lx=0, ly=0, lz=0, lt=0;
  if (charge!==0) {
    const phi=-r*inv;
    const ex=(-rx-phi*sx)*inv, ey=(-ry-phi*sy)*inv, ez=(-rz-phi*sz)*inv;
    const mx=ey*nz-ez*ny+phi*curl*nx, my=ez*nx-ex*nz+phi*curl*ny, mz=ex*ny-ey*nx+phi*curl*nz;
    const {electric:e,magnetic:m}=c;
    const Ex=e*ex+m*mx, Ey=e*ey+m*my, Ez=e*ez+m*mz;
    const Bx=e*mx-m*ex, By=e*my-m*ey, Bz=e*mz-m*ez;
    lx=charge*(ut*Ex+uy*Bz-uz*By);
    ly=charge*(ut*Ey+uz*Bx-ux*Bz);
    lz=charge*(ut*Ez+ux*By-uy*Bx);
    lt=-charge*(ux*Ex+uy*Ey+uz*Ez);
  }

  const tx=f*cx-l*fx, ty=f*cy-l*fy, tz=f*cz-l*fz;
  const ax=2*f*bx+l*fx, ay=2*f*by+l*fy, az=2*f*bz+l*fz;
  const turn=f*l*curl, drift=px*fx+py*fy+pz*fz;
  let x=0, yAcc=0, z=0, t=0;
  for (let i=8;i<20;i+=4) {
    const vx=y[i], vy=y[i+1], vz=y[i+2], vt=y[i+3];
    const h=nx*vx+ny*vy+nz*vz+vt, k=ax*vx+ay*vy+az*vz+drift*h;
    const thrust=acceleration[(i-8)/4];
    x+=thrust*vx; yAcc+=thrust*vy; z+=thrust*vz; t+=thrust*vt;
    const projection=s*((s===1 && i===16 ? -thrust : thrust)+lx*vx+ly*vy+lz*vz+lt*vt);
    out[i]=-.5*(h*tx+k*nx+turn*(ny*vz-nz*vy))-projection*ux;
    out[i+1]=-.5*(h*ty+k*ny+turn*(nz*vx-nx*vz))-projection*uy;
    out[i+2]=-.5*(h*tz+k*nz+turn*(nx*vy-ny*vx))-projection*uz;
    out[i+3]=.5*k-projection*ut;
  }
  const shift=f*(nx*x+ny*yAcc+nz*z+t);
  out[4]=l*(.5*l*fx+f*(bx-.5*cx))+lx+x+shift*nx;
  out[5]=l*(.5*l*fy+f*(by-.5*cy))+ly+yAcc+shift*ny;
  out[6]=l*(.5*l*fz+f*(bz-.5*cz))+lz+z+shift*nz;
  out[7]=lt+shift-t;
}

// Inner-horizon sheet numbering follows the future timelike axis, never
// the coordinate velocity of a spacelike observer. Resolve signed crossings
// on each accepted segment so reversing a trajectory undoes its offsets.
function innerOffset(c:Transport,start:number[],end:number[],r0:number,r1:number): number {
  const a=c.spin, gap=.25-a*a-c.q2;
  if (gap<0) return 0;
  const r=(a*a+c.q2)/(.5+Math.sqrt(gap)), inside=r1<r;
  if ((r0<r)===inside || (r===0 && a===0)) return 0;
  const offset=inside ? 1 : -1;
  const axis=c.causalSign===1 ? 16 : 4;
  const at=(i:number,t:number) => start[i]+t*(end[i]-start[i]);
  const dx=end[0]-start[0], dy=end[1]-start[1], dz=end[2]-start[2];
  const radial=(t:number,x:number,y:number,z:number) => {
    const hx=at(axis,t), hy=at(axis+1,t), hz=at(axis+2,t), ht=at(axis+3,t);
    const X=at(0,t), Y=at(1,t), Z=at(2,t);
    const mu=r===0 ? 1/y : Y/r, d=r*r+a*a, direction=c.outgoing ? -1 : 1;
    const along=((direction*r*X-a*Z)*hx+(direction*r*Z+a*X)*hz)/d+direction*mu*hy+ht;
    const norm=hx*hx+hy*hy+hz*hz-ht*ht+along*along*(r-c.q2)/(r*r+a*a*mu*mu);
    if (!(norm<0)) return NaN;
    const h=c.future*(x*hx+y*hy+z*hz);
    const scale=Math.abs(x*hx)+Math.abs(y*hy)+Math.abs(z*hz);
    return Math.abs(h)>1e-12*Math.max(1,scale) ? h<0 ? offset : 0 : NaN;
  };
  if (r===0) {
    const t=-start[1]/dy;
    if (!(t>=0 && t<=1)) return NaN;
    const cos2=1-(at(0,t)**2+at(2,t)**2)/(a*a);
    if (!(cos2>0)) return NaN;
    const cos=Math.sign(r0!==0 ? start[1]/r0 : end[1]/r1)*Math.sqrt(cos2);
    return radial(t,0,1/cos,0);
  }

  const wx=1/(r*r+a*a), wy=1/(r*r);
  const A=wx*(dx*dx+dz*dz)+wy*dy*dy;
  const B=wx*(start[0]*dx+start[2]*dz)+wy*start[1]*dy;
  const C=wx*(start[0]**2+start[2]**2)+wy*start[1]**2-1;
  const root=-B-(B<0?-1:1)*Math.sqrt(B*B-A*C);
  for (let t of [root/A,root!==0 ? C/root : -B/A]) {
    if (!(t>=-1e-10 && t<=1+1e-10)) continue;
    t=Math.max(0,Math.min(1,t));
    const x=at(0,t), y=at(1,t), z=at(2,t);
    const side=intermediateSign(start,[x,y,z],c.sign,a);
    if (side*r<=0 || (r*(B+t*A)<0)!==inside) continue;
    const scale=r/(r**4+a*a*y*y);
    return radial(t,r*r*x*scale,(r*r+a*a)*y*scale,r*r*z*scale);
  }
  return NaN;
}

// If azimuthal motion dominates, advance the meridian and the azimuth
// separately. The four covectors use (r, θ, χ, v), v=t+s r.
export function axialRate(y:number[],a:number,rho:number) {
  const angular=Math.abs(y[2]*y[4]-y[0]*y[6]);
  if (a===0 || angular<=16*rho) return;
  const speed=Math.hypot((y[0]*y[4]+y[2]*y[6])/rho,y[5]);
  if (angular>rho*speed) return {rate:angular/(rho*rho),speed};
}

function axialPoint(c:Transport,y:number[],sheet:number) {
  const {spin:a,outgoing,q2}=c, rho=y[0];
  const {r,mu,sigma,d}=kerrPoint(rho,y[1],0,a,sheet,outgoing);
  const radius=Math.sqrt(d), sin=rho/radius;
  const delta=(r-.5)**2-(.25-a*a-q2);
  return {a,r,sigma,d,delta,rho,radius,sin,cos:mu,f:(r-q2)/sigma,s:outgoing ? -1 : 1};
}
type AxialPoint=ReturnType<typeof axialPoint>;

function axialMomentum(p:AxialPoint,x:number,y:number,z:number,t:number) {
  const {r,a,s,sin,cos,radius,f,rho}=p;
  const pr=r*sin/radius*x+cos*y+s*(t-a*sin/radius*z), h=s*f*pr;
  return [pr,radius*cos*x-r*sin*y,rho*z-a*sin*sin*h,h-t];
}

function axialVelocity(p:AxialPoint,y:number[],i:number) {
  const {r,a,s,sin,cos,radius,f,rho,delta,d,sigma}=p;
  const dr=(delta*y[i]+s*(a*y[i+2]+d*y[i+3]))/sigma;
  const theta=y[i+1]/sigma, h=s*f*y[i];
  return [r*sin/radius*dr+radius*cos*theta,cos*dr-r*sin*theta,(y[i+2]+a*sin*sin*h)/rho,h-y[i+3]];
}

function axialRaise(p:AxialPoint,y:number[],i:number) {
  const {s,a,sin,d,delta,sigma}=p, angular=y[i+2]+a*sin*sin*y[i+3];
  return [(delta*y[i]+s*(a*y[i+2]+d*y[i+3]))/sigma,y[i+1]/sigma,
          (angular/(sin*sin)+s*a*y[i])/sigma,(a*angular+s*d*y[i])/sigma];
}

function axialNorm(p:AxialPoint,y:number[]) {
  const {s,a,sin,d,delta,sigma}=p;
  const positive=y[5]**2+(y[6]/sin+a*sin*y[7])**2, linear=2*s*(a*y[6]+d*y[7]);
  const scale=(Math.abs(delta)*y[4]*y[4]+Math.abs(linear*y[4])+positive)/sigma;
  return {norm:((delta*y[4]+linear)*y[4]+positive)/sigma,scale};
}

function axialRateOfChange(c:Transport,y:number[],side:number,out:number[]) {
  const point=axialPoint(c,y,side);
  const {r,a,s,sin,cos,d,sigma,f,rho}=point;
  const velocity=axialVelocity(point,y,4), u=axialRaise(point,y,4);
  for (let i=0;i<4;i++) out[i]=velocity[i];
  out[2]/=rho;

  const mass=axisProduct(y,4,u,0), sin2=sin*sin;
  out[4]=((.5-r)*y[4]*y[4]-2*s*r*y[7]*y[4]+r*mass)/sigma;
  out[5]=(y[6]*y[6]/sin2-a*a*sin2*(y[7]**2+mass))*cos/(sin*sigma);
  out[6]=out[7]=0;
  const field=[0,0,0,0];
  if (c.charge!==0) {
    const e=(r*r-a*a*cos*cos)/(sigma*sigma), m=2*a*r*cos/(sigma*sigma);
    const E=c.electric*e+c.magnetic*m, B=c.magnetic*e-c.electric*m;
    field[0]=c.charge*s*y[4]*E;
    field[1]=-c.charge*B*(y[6]/sin+a*sin*y[7]);
    field[2]=c.charge*(a*sin2*E*u[0]+d*sin*B*u[1]);
    field[3]=c.charge*(-E*u[0]-a*sin*B*u[1]);
    for (let i=0;i<4;i++) out[4+i]+=field[i];
  }

  // Only the radial and polar derivatives of Σ g^{-1} are nonzero.
  const radial=(i:number) => (2*r-1)*y[i]+2*s*r*y[i+3];
  const polar=(i:number) => -2*cos*y[i+2]/(sin2*sin);
  const dr=radial(4), dt=polar(4), drTime=2*s*r*y[4], dtTime=2*a*a*sin*cos*y[7];
  const grad=[2*r,-2*a*a*sin*cos,0,0], gu=axisProduct(grad,0,u,0);
  for (let i=8;i<20;i+=4) {
    const e=axialRaise(point,y,i);
    const x=e[0]*dr-u[0]*radial(i), z=e[1]*dt-u[1]*polar(i);
    const t=e[0]*drTime-u[0]*2*s*r*y[i]+e[1]*dtTime-u[1]*2*a*a*sin*cos*y[i+3];
    const along=t-a*sin2*z, shift=s*x+f*along;
    const transport=[s*along-y[i]*dr-y[i+3]*drTime,-y[i+2]*dt-y[i+3]*dtTime,
                     sin2*(d*z-a*shift),shift-t];
    const bu=axisProduct(y,i,u,0), ge=axisProduct(grad,0,e,0);
    const thrust=c.acceleration[(i-8)/4];
    const acc=i===16 && c.causalSign===1 ? -thrust : thrust;
    const projected=c.causalSign*(acc+axisProduct(field,0,e,0));
    for (let j=0;j<4;j++) {
      out[j+4]+=thrust*y[i+j];
      const rate=transport[j]+bu*grad[j]+gu*y[i+j]-ge*y[4+j];
      out[i+j]=.5/sigma*rate-projected*y[4+j];
    }
  }
}

function consistent(before:{norm:number,scale:number},after:{norm:number,scale:number}) {
  const tolerance=2e-8*Math.max(1,Math.abs(before.norm))+2e-14*Math.max(before.scale,after.scale);
  return Math.abs(before.norm-after.norm)<=tolerance;
}

const root=Math.sqrt(15);
const coefficients=[
  [5/36,2/9-root/15,5/36-root/30],
  [5/36+root/24,2/9,5/36-root/24],
  [5/36+root/30,2/9+root/15,5/36],
  [5/18,4/9,5/18],
];

const rates=()=>Array.from({length:3},()=>Array<number>(20).fill(0));

// Three-stage, sixth-order Gauss collocation on the CPU. Reuse the stages
// across substeps and only commit a converged, causally consistent frame.
export class ObserverStep {
  private k=rates();
  private next=rates();
  private stage=Array<number>(20).fill(0);

  private collocate(c:Transport,y:number[],dt:number,axial=false) {
    const rate=axial ? axialRateOfChange : kerrRate;
    const {spin:a,sign}=c;
    let k=this.k, next=this.next;
    const stage=this.stage;
    rate(c,y,sign,k[0]);
    for (let i=0;i<20;i++) k[1][i]=k[2][i]=k[0][i];
    for (let iteration=0;iteration<24;iteration++) {
      let error=0;
      for (let j=0;j<3;j++) {
        const [u,v,w]=coefficients[j];
        for (let i=0;i<20;i++) stage[i]=y[i]+dt*u*k[0][i]+dt*v*k[1][i]+dt*w*k[2][i];
        rate(c,stage,intermediateSign(y,stage,sign,a,axial),next[j]);
        for (let i=0;i<20;i++) {
          error=Math.max(error,Math.abs(dt*(next[j][i]-k[j][i]))/(1+Math.abs(stage[i])));
        }
      }
      if (!Number.isFinite(error)) return false;
      [k,next]=[next,k];
      if (error<2e-14) {
        const [u,v,w]=coefficients[3];
        for (let i=0;i<20;i++) stage[i]=y[i]+dt*u*k[0][i]+dt*v*k[1][i]+dt*w*k[2][i];
        return true;
      }
    }
    return false;
  }

  // Cache the angular covectors only while the complete source state,
  // metric, radial sheet and KS chart agree with the previous substep.
  private axial?: {source:number[],momentum:number[],spin:number,q2:number,sign:number,outgoing:boolean};

  private cachedAxial(c:Transport,start:number[]) {
    const old=this.axial;
    if (old && old.spin===c.spin && old.q2===c.q2 && old.sign===c.sign &&
        old.outgoing===c.outgoing && start.every((x,i)=>x===old.source[i])) return old;
  }

  switchChart(c:Transport,start:number[],target:number[]): void {
    const cached=this.cachedAxial(c,start);
    if (!cached) return;
    const y=cached.momentum, p=axialPoint(c,y,c.sign);
    // Only the radial momentum changes. Preserve pθ, L and pt.
    if (p.delta===0) { this.axial=undefined; return; }
    for (let i=4;i<20;i+=4) y[i]+=2*p.s*(p.a*y[i+2]+p.d*y[i+3])/p.delta;
    y[3]=target[3];
    cached.outgoing=!cached.outgoing;
    cached.source=target.slice();
  }

  private integrateAxial(c:Transport,start:number[],dt:number) {
    const {spin,q2,sign,outgoing}=c;
    const rho=Math.hypot(start[0],start[2]), sin=start[0]/rho, cos=start[2]/rho;
    const old=this.cachedAxial(c,start);
    const initial=old ? old.momentum.slice() : start.slice();
    if (!old) initial[0]=rho;
    initial[2]=0;
    const p=axialPoint(c,initial,sign);
    if (!old) {
      for (let i=4;i<20;i+=4) {
        const x=sin*start[i]+cos*start[i+2], z=cos*start[i]-sin*start[i+2];
        initial.splice(i,4,...axialMomentum(p,x,start[i+1],z,start[i+3]));
      }
    }
    if (!this.collocate(c,initial,dt,true)) return;
    const y=this.stage, sheet=intermediateSign(initial,y,sign,spin,true);
    const q=axialPoint(c,y,sheet);
    if (!consistent(axialNorm(p,initial),axialNorm(q,y))) return;
    orthonormalizeBody(y,c.causalSign,false,(i,j) => axisProduct(y,i,axialRaise(q,y,j),0));
    const state=[y[0]*sin,y[1],y[0]*cos,y[3]];
    for (let i=4;i<20;i+=4) {
      const [x,h,z,t]=axialVelocity(q,y,i);
      state.push(sin*x+cos*z,h,cos*x-sin*z,t);
    }
    if (!state.every(Number.isFinite) || !Number.isFinite(y[2])) return;
    // Test the meridian chord before rotating, or a fast azimuthal arc
    // could appear to cross the inner horizon.
    const offset=innerOffset(c,start,state,p.r,q.r);
    if (!Number.isFinite(offset)) return;
    const sn=Math.sin(y[2]), cs=Math.cos(y[2]);
    for (let i=0;i<20;i+=4) {
      const x=state[i], z=state[i+2];
      state[i]=cs*x+sn*z;
      state[i+2]=cs*z-sn*x;
    }
    this.axial={source:state.slice(),momentum:y.slice(),spin,q2,sign:sheet,outgoing};
    return {state,sheet,offset};
  }

  integrate(c:Transport,start:number[],dt:number,axial:boolean) {
    if (axial) return this.integrateAxial(c,start,dt);
    this.axial=undefined;
    const {spin:a,q2,sign,outgoing}=c;
    const p=kerrPoint(start[0],start[1],start[2],a,sign,outgoing);
    const initial=start.slice(), shift=(p.r-q2)/p.sigma*projection(p,start,4);
    initial[4]+=shift*p.nx;
    initial[5]+=shift*p.ny;
    initial[6]+=shift*p.nz;
    initial[7]=shift-start[7];
    if (!this.collocate(c,initial,dt)) return;
    const stage=this.stage;
    const sheet=intermediateSign(start,stage,sign,a);
    const q=kerrPoint(stage[0],stage[1],stage[2],a,sheet,outgoing);
    const before=momentumNorm(p,initial,q2), after=momentumNorm(q,stage,q2);
    if (!consistent(before,after)) return;

    const f=(q.r-q2)/q.sigma;
    const h=f*(q.nx*stage[4]+q.ny*stage[5]+q.nz*stage[6]-stage[7]);
    stage[4]-=h*q.nx;
    stage[5]-=h*q.ny;
    stage[6]-=h*q.nz;
    stage[7]=h-stage[7];
    // Don't rescale U here: a common scale would perturb E and L.
    orthonormalizeBody(stage,c.causalSign,false,(i,j) =>
      axisProduct(stage,i,stage,j)-2*stage[i+3]*stage[j+3]+f*projection(q,stage,i)*projection(q,stage,j));
    if (!stage.every(Number.isFinite)) return;
    const offset=innerOffset(c,start,stage,p.r,q.r);
    if (!Number.isFinite(offset)) return;
    return {state:stage.slice(),sheet,offset};
  }
}
