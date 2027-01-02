import type { Vec3 } from '../camera/camera.ts';
import { metricCharge, type Parameters } from './parameters.ts';
import { radiusLightYears } from '../renderer/temporal.ts';

// The UI sheet is relative to the sign of M. The trajectory uses signed r.
export function physicalSheet(p: Parameters): 1 | -1 {
  if (!p.maximalExtension) return 1;
  return p.massSolar < 0 ? (p.universeSign === 1 ? -1 : 1) : p.universeSign;
}

// ApplicationUpdate.cpp: the integrator counts directed crossings on accepted
// steps. Only the ordinary camera infers them from consecutive positions.
export class UniverseState {
  private previous?: Vec3;
  private previousR?: number;
  private configuration = '';
  reset(): void { this.previous=undefined;this.previousR=undefined;this.configuration=''; }
  update(position: readonly number[], parameters: Parameters, transportedSign?: number, transportedOffset?: number): void {
    const p=parameters,f=Math.fround,rs=radiusLightYears(p.massSolar);
    if (!p.maximalExtension) { this.reset();return; }
    if (transportedOffset !== undefined && (transportedSign === 1 || transportedSign === -1)) {
      this.reset();
      p.universeSign = p.massSolar < 0 ? (transportedSign === 1 ? -1 : 1) : transportedSign;
      p.universeIndex = ((p.universeIndex + transportedOffset) % 3 + 3) % 3 as 0 | 1 | 2;
      return;
    }
    const config = () => `${physicalSheet(p)},${p.universeIndex},${p.imaginaryCharge},${p.charge},${p.magneticCharge},${p.spin},${p.massSolar}`;
    if(this.configuration && this.configuration!==config())this.reset();
    const current=position.slice(0,3).map(x=>f(x*rs)) as Vec3;
    const M=f(.5*rs),a=f(f(p.spin)*M),Q=f(f(metricCharge(p))*M),a2=f(a*a),Q2=p.imaginaryCharge ? -f(Q*Q) : f(Q*Q);
    if (transportedSign===1 || transportedSign===-1) p.universeSign=transportedSign;
    else if(this.previous && f(this.previous[1]*current[1])<=0) {
      const denom=f(this.previous[1]-current[1]);
      if(Math.abs(denom)>0) {
        const t=f(this.previous[1]/denom),x=f(this.previous[0]+f(t*f(current[0]-this.previous[0]))),z=f(this.previous[2]+f(t*f(current[2]-this.previous[2])));
        if(f(f(x*x)+f(z*z))<a2)p.universeSign=p.universeSign===1?-1:1;
      }
    }
    const R2=f(f(f(current[0]*current[0])+f(current[1]*current[1]))+f(current[2]*current[2]));
    const b=f(R2-a2),c=f(a2*f(current[1]*current[1]));
    const radial=f(Math.sqrt(f(f(b*b)+f(4*c))));
    const r2=b>=0 ? f(.5*f(b+radial)) : f(2*c/f(radial-b));
    const r=f(Math.sqrt(Math.max(0,r2)))*physicalSheet(p);
    const discriminant=f(f(f(M*M)-a2)-Q2);
    if(discriminant>=0 && this.previousR!==undefined) {
      const inner=f(f(a2+Q2)/f(M+f(Math.sqrt(discriminant))));
      const offset=Number(r<inner)-Number(this.previousR<inner);
      p.universeIndex=((p.universeIndex+offset+3)%3) as 0|1|2;
    }
    this.previous=current;this.previousR=r;
    this.configuration=config();
  }
}
