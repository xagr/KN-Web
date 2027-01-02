// NPGS d3a5eb2, SeparatedMedia / SeparatedReadout. Consume monotonically
// ordered Gauss prefixes, retaining only the current monotone interval.
struct MediaStream {
    disk: bool, jet: bool, boost: bool,
    phase: vec2f, thermal: vec2f, angle: f32,
    range: vec2f, surface: f32, unit: f32,
    arc: AngularArc, norm: f32, speed: f32, rate: f32, index: i32,
    height: f32, origin: f32, rates: vec2f,
    failed: bool,
};
var<private> stream: MediaStream;

fn BeginMedia(uv: vec2f, initial: SeparatedInitial, o: TransportOrbit, unit: f32,
              horizon: f32, naked: bool) {
    let g = emission.geometry;
    let m = emission.material;
    let positive = blackHole.massSolar > 0.0;
    stream.unit = unit;
    stream.disk = DISK_ENABLED && positive && emission.control.x > 0.5 && (m.z>0.0 || m.w>0.0)
               && IsAccretionDiskVisible(g.x,g.y,g.z,g.w,m.z,m.w);
    stream.jet = JET_ENABLED && positive && emission.control.y > 0.5 && IsJetVisible(m.y,emission.jet.y);
    stream.range = vec2f(1e30,-1e30);
    if (stream.disk) {
        stream.phase.x = RandomStep(uv,game.time);
        stream.thermal = DiskThermodynamics(blackHole.massSolar,blackHole.spin,m.x,m.y);
        stream.boost = any(emission.effects.yz > vec2f(0));
        stream.range = vec2f(select(g.x,0.0,stream.boost),g.y);
    }
    if (stream.jet) {
        stream.phase.y = RandomStep(uv.yx,game.time+0.37);
        let rho = 0.7*g.x;
        stream.range.x = min(stream.range.x,sqrt(max(0.0,rho*rho-o.a*o.a)));
        stream.range.y = max(stream.range.y,30.0*g.x);
    }
    if (DENSE_STAR_ENABLED && emission.starControl.y>0.5) {
        let r = emission.starSurface.x;
        // A rejected surface must neither truncate the ray nor mask
        // earlier media. Its co-rotating energy has the sign of P(r).
        if ((naked || r>horizon) && (MaximalExtensionEnabled() || TransportP(r,o)*ReceiverEnergy >= 0.0)) {
            stream.surface = r;
        }
    }

    stream.arc = AngularArc(initial.n,initial.w,0);
    let ae = o.a*o.e;
    let a2 = ae*ae;
    let y = initial.n.y;
    stream.norm = initial.carter+o.l*o.l;
    stream.speed = sqrt(max(0.0,stream.norm+a2));
    stream.rate = 32.0*sqrt(dot(initial.w,initial.w)+a2)*max(1.0,game.quality);
    // N_y = b sin(chi). Bound the phase of the entire interval before
    // reconstructing any angular samples or local Kerr-Schild geometry.
    let d = stream.norm-a2;
    if (d>0.0 && initial.carter>0.0) {
        let omega2 = 0.5*(d+sqrt(d*d+4.0*a2*initial.carter));
        let b2 = initial.carter/omega2;
        stream.height = sqrt(b2);
        stream.origin = atan2(y*sqrt(omega2+a2*y*y),initial.w.y)/kPi;
        stream.rates = sqrt(vec2f(omega2,omega2+a2*b2))/kPi;
    }
}

fn MediaUniverse(offset: i32) -> bool {
    return (i32(blackHole.extension.z)-offset)%3 == 0;
}

fn DiskSupport(r: f32, n: f32, a: f32) -> bool {
    let g = emission.geometry;
    let excess = r*n-g.z;
    let threshold = excess+3.0*g.w;
    return excess<=0.0 || threshold*threshold<=g.w*g.w*(r*r+a*a)*(1.0-n*n);
}

fn AngularSupport(start: vec4f, end: vec4f, a: f32) -> bool {
    let lo = min(start.x,end.x);
    let hi = max(start.x,end.x);
    if (lo<=0.0 || stream.height==0.0 || (stream.boost && lo<1.6+pow(abs(blackHole.spin),2.0/3.0))) {
        return true;
    }
    let upper = start.y*stream.rates.x;
    let lower = end.y*stream.rates.y;
    let mid = stream.origin+0.5*(upper+lower);
    let span = 0.5*(upper-lower);
    let distance = abs(mid-round(mid));
    let margin = 1.0/64.0;
    let minimum = stream.height*sin(kPi*max(0.0,distance-span));
    let g = emission.geometry;
    if (stream.jet && lo<=30.0*g.x+margin) {
        let maximum = stream.height*sin(kPi*min(0.5,distance+span));
        let radialLo = lo*sqrt(max(0.0,1.0-maximum*maximum));
        let radialHi = sqrt(max(0.0,(hi*hi+a*a)*(1.0-minimum*minimum)));
        if (radialLo<=1.3*g.x+0.25*lo*maximum+1.25*margin &&
            radialHi>=0.7*g.x+0.15*lo*minimum-1.15*margin) { return true; }
    }
    let left = max(lo,g.x);
    let right = min(hi,g.y);
    if (!stream.disk || left>right) { return false; }
    let n = max(0.0,minimum-margin/left);
    return DiskSupport(left,n,a) || DiskSupport(right,n,a);
}

// The final gamma is not known while streaming. Anchor full RKN steps at
// the camera, at the original 32 steps/radian. A fractional read never
// moves the cursor, so opacity, sampling phase and grid hits cannot steer it.
fn StreamAngular(gamma: f32, o: TransportOrbit) -> AngularArc {
    let ae = o.a*o.e;
    if (ae==0.0) { return AdvanceAngular(stream.arc.n,stream.arc.w,gamma,0.0,1.0); }
    let requested = -gamma*stream.rate;
    if (!(requested>=0.0 && requested<=f32(MAX_ANGULAR_STEPS))) {
        stream.failed = true;
        return stream.arc;
    }
    let count = i32(requested);
    let h = -1.0/stream.rate;
    var arc = stream.arc;
    for (var i=stream.index; i<count; i++) {
        arc = AngularStep(arc,h,ae*ae,stream.norm);
    }
    stream.index = count;
    stream.arc = arc;
    return AngularStep(arc,gamma-h*f32(count),ae*ae,stream.norm);
}

struct StreamKnot {
    point: vec4f, // signed r, gamma, chart azimuth and radial coordinate time
    v: f32, f: f32,
};

fn StreamKnotAt(point: vec4f, chart: f32, dir: f32, m: TransportMap, o: TransportOrbit) -> StreamKnot {
    let r = point.x;
    let p = TransportP(r,o);
    let delta = r*r+o.a*o.a-(r-o.q2)*RadialFade(abs(r)).x;
    var potential = fma(-delta,o.k,p*p);
    if (m.side!=0.0 && abs(r)<=100.0 && abs(m.root)<=100.0) {
        let x = m.side*(r-m.root);
        let e2 = o.e*o.e;
        potential = x*(m.slope+x*(6.0*e2*m.root*m.root+o.b+x*e2*(4.0*m.side*m.root+x)));
    }
    let v = -dir*sqrt(max(0.0,potential));
    var f: f32;
    if (abs(p-chart*v)>abs(p+chart*v)) { f = o.k/(p-chart*v); }
    else { f = (p+chart*v)/delta; }
    return StreamKnot(point,v,f);
}

struct StreamEvent {
    position: vec4f, tangent: vec4f, polar: f32,
};

fn StreamCoordinates(knot: StreamKnot, chart: f32, o: TransportOrbit) -> StreamEvent {
    let r = knot.point.x;
    let rr = r*r+o.a*o.a;
    let rho = sqrt(rr);
    let arc = StreamAngular(knot.point.y,o);
    let n = normalize(TransportRotate(arc.n,knot.point.z));
    var w = TransportRotate(arc.w,knot.point.z);
    w -= dot(n,w)*n;
    let sigma = r*r+o.a*o.a*n.y*n.y;
    let pr = chart*(rr*knot.f-TransportP(r,o));
    let radial = (r*pr-o.a*o.a*n.y*w.y)/sigma;
    let p = vec3f((w.x+radial*n.x)/rho,(r*w.y+pr*n.y)/sigma,(w.z+radial*n.z)/rho);
    let x = vec4f(vec3f(rho,r,rho)*n,knot.point.w+o.a*o.a*o.e*arc.polar);
    let l = vec3f((chart*r*n.x-o.a*n.z)/rho,chart*n.y,(chart*r*n.z+o.a*n.x)/rho);
    let fade = RadialFade(abs(r));
    let mass = (r-o.q2)*fade.x;
    let axis = vec3f(r*n.x/rho,n.y,r*n.z/rho);
    var tangent = vec4f(p,o.e)-(mass*knot.f/sigma)*vec4f(l,-1);
    tangent -= vec4f((fade.y/(2.0+fade.y)*knot.v/sigma)*axis,0);
    return StreamEvent(x,tangent,arc.polar);
}

// Endpoint derivatives of (1/r or r, gamma, azimuth, time + chart*r).
// F' is regular at a horizon. The quintic is used only for large panels.
struct StreamDerivatives { first: vec4f, second: vec4f };
fn StreamSlopes(k: StreamKnot, chart: f32, inverse: bool, o: TransportOrbit) -> StreamDerivatives {
    let r = k.point.x;
    let rr = r*r+o.a*o.a;
    let fade = RadialFade(r);
    let mass = (r-o.q2)*fade.x;
    let dm = fade.x+(r-o.q2)*fade.y;
    let halfSlope = r-0.5*dm;
    let dv = 2.0*o.e*r*TransportP(r,o)-halfSlope*o.k;
    let df = chart*k.f*(2.0*o.e*r-halfSlope*k.f);
    let phi = o.a*(mass*k.f-o.a*o.l)/rr;
    let time = rr*k.f+o.a*o.shiftedL;
    let dphi = (o.a*(dm*k.v*k.f+mass*df)-2.0*r*k.v*phi)/rr;
    let dt = 2.0*r*k.v*k.f+rr*df;
    let dr = select(k.v,-k.v/(r*r),inverse);
    let ddr = select(dv,(2.0*k.v*k.v/r-dv)/(r*r),inverse);
    return StreamDerivatives(vec4f(dr,1,phi,time),vec4f(ddr,0,dphi,dt));
}

fn StreamInsidePanel(a: StreamKnot, b: StreamKnot, chart: f32, dir: f32, u: f32,
                     m: TransportMap, o: TransportOrbit) -> StreamKnot {
    var p = a.point;
    var q = b.point;
    let inverse = min(p.x,q.x)>0.0;
    p.w += chart*p.x;
    q.w += chart*q.x;
    if (inverse) { p.x = 1.0/p.x; q.x = 1.0/q.x; }
    let h = q.y-p.y;
    let left = StreamSlopes(a,chart,inverse,o);
    let right = StreamSlopes(b,chart,inverse,o);
    let d0 = h*left.first;
    let d1 = h*right.first;
    let correction = 3.0*(q-p)-d0-d1;
    let k = u*(1.0-u);
    var point = mix(p,q,u)+k*mix(d0-(q-p),q-p-d1,u)
              + k*k*mix(0.5*h*h*left.second+d0-correction,0.5*h*h*right.second-d1+correction,u);
    if (inverse) { point.x = 1.0/point.x; }
    point.w -= chart*point.x;
    return StreamKnotAt(point,chart,dir,m,o);
}

fn StreamAffine(a: StreamKnot, b: StreamKnot, left: StreamEvent, right: StreamEvent,
                inverse: bool, o: TransportOrbit) -> f32 {
    if (inverse) {
        let h = b.point.y-a.point.y;
        let u = 1.0/vec2f(a.point.x,b.point.x);
        let kappa = -o.b-u*(1.5*o.k+2.0*o.c*u);
        let dk = (1.5*o.k+4.0*o.c*u)*u*u*vec2f(a.v,b.v);
        let x = h*h*(0.5*(kappa.x+kappa.y)+0.1*h*(dk.x-dk.y));
        let g = h*(1.0-x*(1.0/6.0-x*(1.0/120.0-x/5040.0)));
        return -a.point.x*b.point.x*g-o.a*o.a*(right.polar-left.polar);
    }
    let delta = right.position.xyz-left.position.xyz;
    let change = right.tangent.xyz-left.tangent.xyz;
    let average = 0.5*(dot(left.tangent.xyz,left.tangent.xyz)+dot(right.tangent.xyz,right.tangent.xyz));
    return sqrt(dot(delta,delta)/(average-dot(change,change)/12.0));
}

fn StreamShade(base: vec4f, left: StreamEvent, right: StreamEvent, a: StreamKnot,
               b: StreamKnot, chart: f32, o: TransportOrbit) -> vec4f {
    let r0 = a.point.x;
    let r1 = b.point.x;
    let inverse = min(r0,r1)>1.0 && max(r0,r1)<=100.0 && o.e!=0.0;
    let affine = StreamAffine(a,b,left,right,inverse,o);
    if (affine==0.0) { return base; }
    let ratio = select(1.0,r1/r0,inverse);
    let chord = right.position-left.position;
    let l = -affine*left.tangent-chord;
    let r = chord+affine*right.tangent;
    let s = sqrt(ratio);
    let extra = (s-1.0)/(s+1.0);
    let extent = (0.25+extra*extra)*max(abs(l.xyz),abs(r.xyz));
    materialCurve = MaterialCurve(l,r*ratio*ratio,ratio-1.0,-stream.unit/affine,
                                  extent.y,length(extent.xz),SeparatedBoundary(),r1==stream.surface && r1!=0.0);
    let outgoing = chart<0.0;
    let x0 = left.position;
    let x1 = right.position;
    if (stream.boost && r1<1.6+pow(abs(blackHole.spin),2.0/3.0) && min(r0,r1)>0.0) {
        var origin = x0.xyz;
        var finish = x1.xyz;
        if (outgoing) {
            origin = TransportRotate(origin,2.0*TransportShift(r0,false,o).x);
            finish = TransportRotate(finish,2.0*TransportShift(r1,false,o).x);
        }
        let delta = finish-origin;
        let distance = length(delta);
        let scale = distance*length(finish.xz);
        let rotation = select(0.0,dot(-delta.xz,vec2f(finish.z,-finish.x))/scale,scale>0.0);
        let boost = clamp(1.0+emission.effects.w*rotation*clamp(blackHole.spin,-1.0,1.0),0.0,2.0);
        let slope = select(0.0,(r1-r0)/distance,distance>0.0);
        stream.angle += 2.0*distance/(r0+r1)/(1.0+1000.0*slope*slope)*boost
                      * clamp(11.0-40.0*(o.a*o.a+o.q2),0.0,1.0);
    }

    let g = emission.geometry;
    let disk = DISK_ENABLED && stream.disk && max(r0,r1)>=g.x && min(r0,r1)<=g.y;
    let jet = JET_ENABLED && stream.jet && min(r0,r1)<30.0*g.x;
    if (!disk && !jet) { return base; }
    let flags = select(0u,1u,disk) | select(0u,2u,jet) | select(0u,4u,outgoing);
    return ConsumeChord(base,x0,x1,stream.unit*o.e,flags);
}

// Inline and batched rays share both samplers, the two independent phases
// and the exact disk-before-jet transfer order. The temporal covector is
// conserved across charts. Spatial momentum is rebuilt at visible samples.
fn IntegrateChord(base: vec4f, x0: vec4f, x1: vec4f, energy: f32, flags: u32) -> vec4f {
    let a = blackHole.spin*CONST_M;
    let q = blackHole.charge*CONST_M;
    let outgoing = (flags & 4u)!=0u;
    let p = vec4f(0,0,0,-energy);
    let g = emission.geometry;
    let mat = emission.material;
    let c = emission.color;
    var settings = RadiationSettings(g,mat,c,emission.effects,emission.jet,emission.control);
    settings.control.z = f32(MaximalExtensionEnabled());
    var color = base;
    if ((flags & 1u)!=0u) {
        var phase = stream.phase.x;
        color = DiskColorExtended(color,x1,x0,p,p,energy,g.x,g.y,g.z,g.w,mat.z,mat.w,c.x,c.y,
            stream.thermal.x,c.z,c.w,emission.effects.x,stream.thermal.y,1.0,a,q,outgoing,
            stream.angle,&phase,blackHole.blackHoleTime,game.time,settings,MaximalExtensionEnabled());
        stream.phase.x = phase;
    }
    if ((flags & 2u)!=0u) {
        var phase = stream.phase.y;
        color = JetColor(color,x1,x0,p,p,energy,g.x,g.y,emission.jet.x,emission.jet.y,c.x,
            emission.jet.z,mat.y,emission.jet.w,a,q,outgoing,&phase,blackHole.blackHoleTime,game.time,settings);
        stream.phase.y = phase;
    }
    return color;
}

fn ReadMedia(base: vec4f, start: vec4f, end: vec4f, chart: f32, dir: f32,
             m: TransportMap, o: TransportOrbit) -> vec4f {
    let lo = min(start.x,end.x);
    let hi = max(start.x,end.x);
    if (hi<=stream.range.x || lo>=stream.range.y || hi<=stream.surface ||
        !AngularSupport(start,end,o.a)) { return base; }
    let a = StreamKnotAt(start,chart,dir,m,o);
    let b = StreamKnotAt(end,chart,dir,m,o);
    let angle = abs(end.y-start.y)*stream.speed+abs(end.z-start.z);
    let ratio = select(1.0,end.x/start.x,lo>1.0);
    let effort = max(angle*2.65,0.75*abs(log2(ratio)));
    if (!(effort<=f32(MAX_ANGULAR_STEPS))) { stream.failed = true; return base; }
    let blocks = max(1,i32(ceil(effort)));
    var previous = a;
    var left = StreamCoordinates(a,chart,o);
    var color = base;
    for (var j=1; j<=blocks; j++) {
        var knot = b;
        if (j<blocks) {
            let s = f32(j)*sqrt(ratio);
            knot = StreamInsidePanel(a,b,chart,dir,s/(f32(blocks-j)+s),m,o);
        }
        let right = StreamCoordinates(knot,chart,o);
        if (stream.failed) { break; }
        color = StreamShade(color,left,right,previous,knot,chart,o);
        if (MaterialOpaque(color)) { break; }
        previous = knot;
        left = right;
    }
    return color;
}

fn ReadDenseSurface(base: vec4f, n: vec3f, time: f32, o: TransportOrbit) -> vec4f {
    let r = stream.surface;
    let rr = r*r+o.a*o.a;
    let sigma = r*r+o.a*o.a*n.y*n.y;
    let delta = rr-(r-o.q2)*RadialFade(abs(r)).x;
    let energy = stream.unit*TransportP(r,o)/sqrt(sigma*delta);
    let point = vec4f(vec3f(sqrt(rr),r,sqrt(rr))*n,time);
    var settings = DenseStarSettings(emission.starSurface,emission.starControl);
    settings.control.z = f32(MaximalExtensionEnabled());
    let star = ShadeDenseSurface(vec4f(0),point,o.a/rr,energy,blackHole.blackHoleTime,i32(blackHole.nativeDebug),settings);
    return AddMaterialLayer(base,star.rgb,star.a);
}
