// Signed-r transport from NPGS SingleSeparated.glsl. Positive Mino velocity
// points towards the camera. The tracing direction points into its past.
fn TransportP(r: f32, o: TransportOrbit) -> f32 {
    let u = r-0.5;
    if (o.a*o.a+o.q2==0.25 && abs(u)<=0.25) {
        return fma(o.e*u,1.0+u,o.halfP);
    }
    // P = E r² − a (L−aE). Use the same zero for segment cuts and chart selection.
    return fma(o.e,r*r,-o.a*o.shiftedL);
}

fn TransportPotential(r: f32, o: TransportOrbit) -> vec2f {
    if (abs(r)>100.0) { return FarRadialPotential(r,o); }
    return vec2f(NearRayPotential(r,o),fma(4.0*o.e*o.e*r*r+2.0*o.b,r,o.k));
}

fn TransportRoot(cameraR: f32, forbidden: f32, o: TransportOrbit) -> f32 {
    var lo = cameraR;
    var hi = forbidden;
    for (var i=0; i<32; i++) {
        let mid = 0.5*(lo+hi);
        if (mid == lo || mid == hi) { break; }
        if (TransportPotential(mid,o).x > 0.0) { lo = mid; }
        else { hi = mid; }
    }
    if (o.c == 0.0 && lo*hi <= 0.0) { return 0.0; }
    let value = TransportPotential(lo,o);
    if (value.y == 0.0) { return lo; }
    return clamp(lo-value.x/value.y,min(lo,hi),max(lo,hi));
}

struct TransportInterval {
    lower: f32, upper: f32, center: f32, width: f32,
    offsets: vec2f, // exact extremal roots relative to r = 1/2
};

// With Δ = (r−1/2)² the two factors of R are quadratic in u = r−1/2.
// A pair of roots can be closer than one ulp of the KS camera radius.
fn ExtremalOffsets(o: TransportOrbit, factor: f32) -> vec2f {
    let b = o.e+factor*sqrt(max(0.0,o.k));
    let d = fma(b,b,-4.0*o.e*o.halfP);
    if (d<0.0) { return vec2f(1e30); }
    if (o.e==0.0) {
        if (b==0.0) { return vec2f(1e30); }
        return vec2f(-o.halfP/b,1e30);
    }
    let q = -0.5*(b+select(-1.0,1.0,b>=0.0)*sqrt(d));
    if (q==0.0) { return vec2f(0); }
    return vec2f(q/o.e,o.halfP/q);
}

fn ExtremalBounds(r: f32, o: TransportOrbit) -> TransportInterval {
    let roots = vec4f(ExtremalOffsets(o,-1.0),ExtremalOffsets(o,1.0));
    var offsets = vec2f(-1e30,1e30);
    for (var i=0; i<4; i++) {
        let u = roots[i];
        let root = 0.5+u;
        if (abs(root)>100.0) { continue; }
        let p = fma(o.e*u,1.0+u,o.halfP);
        let slope = fma(4.0*o.e*root,p,-2.0*u*o.k);
        if (root<r || (root==r && slope>=0.0)) { offsets.x = max(offsets.x,u); }
        if (root>r || (root==r && slope<=0.0)) { offsets.y = min(offsets.y,u); }
    }
    let edge = SeparatedBoundary();
    let bounds = ExtendFarBounds(r,o,clamp(vec2f(0.5)+offsets,vec2f(-edge),vec2f(edge)));
    return TransportInterval(bounds.x,bounds.y,0,0,offsets);
}

// R' is a depressed cubic. Locate the forbidden extrema on either side
// before refining roots, so an allowed island cannot be skipped.
fn TransportBounds(r: f32, o: TransportOrbit) -> TransportInterval {
    if (o.a*o.a+o.q2==0.25) { return ExtremalBounds(r,o); }
    let e2 = o.e*o.e;
    var points = array<f32,5>(-100.0,100.0,r,r,r);
    var count = 2;
    if (e2 == 0.0) {
        if (o.b != 0.0) { points[2] = -0.5*o.k/o.b; count++; }
    } else {
        let p = o.b/(2.0*e2);
        let q = o.k/(4.0*e2);
        let disc = q*q*0.25+p*p*p/27.0;
        if (disc >= 0.0) {
            let u = -pow(0.5*q+sqrt(disc),1.0/3.0);
            if (u != 0.0) { points[2] = u-p/(3.0*u); }
            else { points[2] = 0.0; }
            count++;
        } else {
            let scale = 2.0*sqrt(-p/3.0);
            let angle = acos(clamp(3.0*q/(p*scale),-1.0,1.0))/3.0;
            let roots = scale*cos(angle+vec3f(2.0943951,-2.0943951,0));
            points[2] = roots.x;
            points[3] = roots.y;
            points[4] = roots.z;
            count += 3;
        }
    }
    var bounds = TransportInterval(-SeparatedBoundary(),SeparatedBoundary(),0,0,vec2f(0));
    var lower = -1e30;
    var upper = 1e30;
    for (var i=0; i<count; i++) {
        var x = points[i];
        if (i>=2) {
            for (var j=0; j<3; j++) {
                let slope = 12.0*e2*x*x+2.0*o.b;
                if (slope == 0.0) { break; }
                x -= TransportPotential(x,o).y/slope;
            }
            if (abs(x) >= 100.0) { continue; }
        }
        let value = TransportPotential(x,o).x;
        if (value <= 0.0) {
            if (x < r) { lower = max(lower,x); }
            if (x > r) { upper = min(upper,x); }
        } else if (i>=2 && 6.0*e2*x*x+o.b > 0.0) {
            let width = sqrt(value/(6.0*e2*x*x+o.b));
            if (bounds.width == 0.0 || width < bounds.width) {
                bounds.center = x;
                bounds.width = width;
            }
        }
    }
    if (lower > -1e30) { bounds.lower = TransportRoot(r,lower,o); }
    if (upper < 1e30) { bounds.upper = TransportRoot(r,upper,o); }
    let far = ExtendFarBounds(r,o,vec2f(bounds.lower,bounds.upper));
    bounds.lower = far.x;
    bounds.upper = far.y;
    return bounds;
}

// Half the outgoing -> ingoing KS shift. Recover log|Delta| at the
// turning point from P²=Delta K even if the radius rounds to a horizon.
fn TransportShift(r: f32, atRoot: bool, o: TransportOrbit) -> vec2f {
    let gap = 0.25-(o.a*o.a+o.q2);
    let x = r-0.5;
    var delta = abs(x*x-gap);
    if (atRoot && o.k > 0.0) {
        let p = TransportP(r,o);
        delta = p*p/o.k;
    }
    let logDelta = log(max(1e-35,delta));
    var g: f32;
    if (gap > 0.0) {
        let h = sqrt(gap);
        g = sign(x)*(0.5*logDelta-log(abs(x)+h))/h;
    } else if (gap < 0.0) {
        let h = sqrt(-gap);
        g = atan(x/h)/h;
    } else {
        g = -sign(x)/max(1e-20,abs(x));
    }
    var phase = 0.0;
    if (o.a != 0.0) { phase = o.a*g+atan2(o.a,r); }
    return vec2f(phase,0.5*logDelta+(0.5-o.q2)*g);
}

struct TransportMap {
    root: f32, side: f32, slope: f32, scale: f32, center: f32, rootP: f32,
};

// Rooted segments use r = root + side * scale * sinh²(t). A second
// map resolves the narrow positive minimum of a near-critical orbit.
fn TransportMapFor(root: f32, side: f32, center: f32, width: f32, o: TransportOrbit, offsets: vec2f) -> TransportMap {
    if (side == 0.0) { return TransportMap(0,0,0,width,center,0); }
    var slope = side*TransportPotential(root,o).y;
    var p = TransportP(root,o);
    if (o.a*o.a+o.q2==0.25 && abs(root)<=100.0) {
        let u = select(offsets.y,offsets.x,side>0.0);
        p = fma(o.e*u,1.0+u,o.halfP);
        slope = side*fma(4.0*o.e*root,p,-2.0*u*o.k);
    }
    let curvature = abs(6.0*o.e*o.e*root*root+o.b);
    let scale = slope/max(1e-20,max(curvature,o.e*o.e));
    return TransportMap(root,side,slope,scale,0,p);
}

fn TransportParameter(r: f32, m: TransportMap) -> f32 {
    if (m.side == 0.0) {
        let t = (r-m.center)/m.scale;
        return sign(t)*asinh(abs(t));
    }
    return asinh(sqrt(max(0.0,m.side*(r-m.root)/m.scale)));
}

// Apply the same analytic root residue and chart primitive to intermediate
// Gauss prefixes and to the exact segment endpoint.
fn TransportPrefix(ra: f32, rb: f32, partial: vec3f, branch: f32, chart: f32,
                   far: bool, residue: bool, m: TransportMap, p0: f32, o: TransportOrbit) -> vec3f {
    let rt = m.root;
    var value = partial;
    if (residue) {
        let ua = sqrt(abs(ra-rt)*m.slope);
        let ub = sqrt(abs(rb-rt)*m.slope);
        let extra = -2.0*o.k*abs(log((abs(p0)+ub)/(abs(p0)+ua)))/(branch*m.slope);
        value += extra*vec3f(0,o.a,rt*rt+o.a*o.a);
    }

    if (!far && o.a != 0.0) { value.y += chart*(atan2(o.a,rb)-atan2(o.a,ra)); }
    value.z -= chart*(rb-ra);
    return value;
}

// Only the grid-free compute entries opt in. Keep the original quadrature
// table lookup for fragment consumers, including spatial grid crossings.
override GRID_FREE_MEDIA: bool = false;

fn TransportGaussNode(j: i32) -> vec2f {
    if (!GRID_FREE_MEDIA) { return vec2f(GAUSS_NODES[j],GAUSS_WEIGHTS[j]); }
    // Mirror the existing eight nodes into two four-element vectors. Preserve
    // node order and the compensated sum, including the positive half.
    let index = min(j,7-j);
    let node = vec4f(GAUSS_NODES[0],GAUSS_NODES[1],GAUSS_NODES[2],GAUSS_NODES[3])[index];
    let weight = vec4f(GAUSS_WEIGHTS[0],GAUSS_WEIGHTS[1],GAUSS_WEIGHTS[2],GAUSS_WEIGHTS[3])[index];
    return vec2f(select(node,-node,j>=4),weight);
}

// Past-directed gamma is always nonpositive. A positive sentinel propagates
// quadrature failure to the caller without entering the angular integrator.
const INVALID_SEGMENT = vec3f(1,0,0);

// One panel sequence for Mino time, azimuth and KS time. Choose the
// regular chart separately on each interval of constant sign(P).
fn TransportSegment(ra: f32, rb: f32, branch: f32, far: bool, m: TransportMap,
                    o: TransportOrbit, detail: f32, rotating: bool, prefix: vec3f,
                    volume: bool, color: ptr<function,vec4f>) -> vec3f {
    if (!(m.scale>0.0)) { return INVALID_SEGMENT; }
    let direction = sign(rb-ra);
    let start = TransportParameter(ra,m);
    let end = TransportParameter(rb,m);
    // Resolve the sharp dragging peak between the horizons even if its
    // regular parameter spans only a fraction of a panel.
    let strong = !far && min(abs(ra),abs(rb))<1.5;
    let density = select(1.5,4.0,strong || m.center!=0.0);
    let request = detail*max(select(1.0,4.0,strong),density*abs(end-start));
    if (!SeparatedFinite(vec4f(start,end,request,m.scale)) || request>f32(MAX_RADIAL_PANELS)) {
        return INVALID_SEGMENT;
    }
    let panels = i32(ceil(request));
    let h = (end-start)/f32(panels);
    let rt = m.root;
    let p0 = m.rootP;
    let e2 = o.e*o.e;
    // In the rotating frame integrate d(phase)/dγ + L. Combine L−aE
    // before quadrature instead of subtracting two large accumulated angles.
    let nearOffset = select(-o.a*o.e,o.shiftedL,rotating);
    let farOffset = select(0.0,o.l,rotating);
    let residue = !far && m.side != 0.0 && branch*p0 > 0.0 &&
                  p0*p0 < 0.0625*m.slope*m.scale;
    let chart = select(branch*direction,1.0,far);
    // Retain only the panel boundaries that intersect the material range.
    // Keep shading outside the quadrature loop so Metal can retire its live
    // sums, root coefficients and residue state before sampling the disk.
    var points: array<vec4f,9>;
    var count = 0;
    var first = 0;
    var last = 0;
    var stride = 1;
    if (CURVED_MEDIA && volume && h!=0.0) {
        let left = clamp(ra,stream.range.x,stream.range.y);
        let right = clamp(rb,stream.range.x,stream.range.y);
        first = clamp(i32(floor((TransportParameter(left,m)-start)/h)),0,panels-1);
        last = clamp(i32(ceil((TransportParameter(right,m)-start)/h)),first+1,panels);
        let weak = !far && m.side>0.0 && rt>=2.25 && abs(o.a)+sqrt(abs(o.q2))<rt/3.0;
        let budget = select(select(8,4,far),select(4,2,rt>=5.0),weak);
        stride = (last-first+budget-1)/budget;
        if (first==0) { points[0] = vec4f(ra,prefix); count = 1; }
    }
    var sum = vec3f(0);
    var comp = vec3f(0);
    for (var i=0; i<panels; i++) {
        let mid = start+(f32(i)+0.5)*h;
        for (var j=0; j<8; j++) {
            let node = TransportGaussNode(j);
            let t = mid+0.5*h*node.x;
            let sh = sinh(t);
            var r: f32;
            var speed: f32;
            var weight: f32;
            var x = 0.0;
            if (m.side != 0.0) {
                x = m.scale*sh*sh;
                r = rt+m.side*x;
                var g = m.slope+x*(6.0*e2*rt*rt+o.b+x*e2*(4.0*m.side*rt+x));
                if (far || abs(rt)>100.0) {
                    if (x>1e-4*abs(rt)) {
                        let mass = (r-o.q2)*RadialFade(abs(r)).x;
                        let mass0 = (rt-o.q2)*RadialFade(abs(rt)).x;
                        g = m.side*(r+rt)*(e2*(r*r+rt*rt)+o.b)+o.k*(mass-mass0)/x;
                    } else { g = m.slope; }
                }
                if (!(g>0.0)) { return INVALID_SEGMENT; }
                speed = sqrt(x*g);
                weight = 2.0*sqrt((m.scale+x)/g);
            } else {
                r = m.center+m.scale*sh;
                var potential: f32;
                if (far) { potential = FarRadialPotential(r,o).x; }
                else { potential = NearRayPotential(r,o); }
                if (!(potential>0.0)) { return INVALID_SEGMENT; }
                speed = sqrt(potential);
                weight = m.scale*cosh(t)/speed;
            }
            let rr = r*r+o.a*o.a;
            let p = TransportP(r,o);
            var rate: vec3f;
            if (far) {
                let mass = (r-o.q2)*RadialFade(abs(r)).x;
                let f = (p-direction*speed)/(rr-mass);
                rate = weight*vec3f(1,o.a*(mass*f-o.a*o.l)/rr+farOffset,rr*f+o.a*o.shiftedL);
            } else {
                let denom = p+branch*speed;
                if (!(branch*denom>0.0)) { return INVALID_SEGMENT; }
                let f = o.k/denom;
                rate = weight*vec3f(1,fma(o.a,f,nearOffset),rr*f+o.a*o.shiftedL);
                if (residue) {
                    let g0 = sqrt(m.slope);
                    let singular = 2.0*sqrt(m.scale+x)*o.k/(g0*(p0+branch*g0*sqrt(x)));
                    rate -= singular*vec3f(0,o.a,rt*rt+o.a*o.a);
                }
            }
            let term = node.y*rate-comp;
            let next = sum+term;
            comp = (next-sum)-term;
            sum = next;
        }
        let boundary = i+1;
        if (CURVED_MEDIA && boundary>=first && boundary<=last &&
            (boundary==last || (boundary-first)%stride==0)) {
            var radius = rb;
            if (i+1<panels) {
                let sh = sinh(start+f32(i+1)*h);
                radius = select(m.center+m.scale*sh,rt+m.side*m.scale*sh*sh,m.side!=0.0);
                radius = clamp(radius,min(ra,rb),max(ra,rb));
            }
            let delta = TransportPrefix(ra,radius,-0.5*abs(h)*sum,branch,chart,far,residue,m,p0,o);
            points[count] = vec4f(radius,prefix+delta);
            count++;
        }
    }
    if (CURVED_MEDIA) {
        for (var i=1; i<count; i++) {
            *color = ReadMedia(*color,points[i-1],points[i],chart,direction,m,o);
            if (stream.failed || !SeparatedFinite(*color)) { return INVALID_SEGMENT; }
            if (MaterialOpaque(*color)) { break; }
        }
    }
    return TransportPrefix(ra,rb,-0.5*abs(h)*sum,branch,chart,far,residue,m,p0,o);
}

// y = cos(theta), y'² = Carter + delta*y² − (aE)²*y⁴.
// Return a bound on the residual angular frequency, or zero to keep
// the sphere RKN integrator. This test applies to the entire orbit,
// including all grid events. The coordinates must stay away from the poles.
fn PolarFrequency(a2: f32, delta: f32, carter: f32, y: f32) -> f32 {
    if (!(a2>0.0 && abs(y)<0.5 && abs(delta)<0.25*a2)) { return 0.0; }
    // Upper root of u² − delta*u − (aE)²*Carter = 0 for u=(aE*y)².
    // With negative delta, rationalize the root to avoid cancellation.
    let product = a2*max(carter,0.0);
    let disc = sqrt(delta*delta+4.0*product);
    var bound = 0.5*(delta+disc);
    if (delta<0.0) { bound = 2.0*product/(disc-delta); }
    bound = max(bound,a2*y*y);
    if (!(bound<0.25*a2)) { return 0.0; }
    // |d(y'')/dy| = |delta − 6u| attains its maximum at an endpoint.
    return sqrt(max(abs(delta),abs(delta-6.0*bound)));
}

// N and W are the physical angular vectors expressed in axes rotated by
// L*gamma. Only the nonlinear azimuthal residual remains to be integrated.
fn EquatorialArc(n: vec3f, w: vec3f, gamma: f32, a2: f32, delta: f32, l: f32, count: i32) -> AngularArc {
    let h = gamma/f32(count);
    var y = n.y;
    var v = w.y;
    var integral = vec2f(0);
    for (var i=0; i<count; i++) {
        let k1 = (delta-2.0*a2*y*y)*y;
        let mid = y+0.5*h*v+0.125*h*h*k1;
        let k2 = (delta-2.0*a2*mid*mid)*mid;
        let end = y+h*v+0.5*h*h*k2;
        let k3 = (delta-2.0*a2*end*end)*end;
        let yy = vec3f(y*y,mid*mid,end*end);
        if (any(yy>=vec3f(1))) { return AngularArc(); }
        let weights = (h/6.0)*vec3f(1,4,1);
        integral += vec2f(dot(weights,yy),dot(weights,yy/(1.0-yy)));
        y += h*v+(h*h/6.0)*(k1+2.0*k2);
        v += (h/6.0)*(k1+4.0*k2+k3);
    }
    let angle = l*integral.y;
    let radius2 = 1.0-y*y;
    if (!(radius2>0.0) || !SeparatedFinite(vec4f(angle,y,v,integral.x))) { return AngularArc(); }
    let xz = sqrt(radius2)*(cos(angle)*n.xz+sin(angle)*vec2f(n.z,-n.x))/length(n.xz);
    let wxz = (l*vec2f(xz.y,-xz.x)-y*v*xz)/radius2;
    return AngularArc(vec3f(xz.x,y,xz.y),vec3f(wxz.x,v,wxz.y),integral.x);
}

fn TransportRotate(n: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    return vec3f(c*n.x+s*n.z,n.y,-s*n.x+c*n.z);
}

// The r=0 disk is a polar grid, not another ellipsoid.
fn TransportDisk(base: vec4f, n: vec3f, a: f32, energy: f32, tag: u32, colored: bool) -> vec4f {
    let rho = length(n.xz);
    let line = clamp(select(0.001,0.002,colored)*abs(a)*rho,0.01,0.1);
    let width = vec2f(line/max(0.1,rho),line);
    let phase = vec2f(atan2(n.z,select(n.x,1.0,rho==0.0))*12.0/kPi,5.0*rho);
    RecordGridPhase(phase,width,tag);
    let coverage = 1.0-smoothstep(vec2f(0),width,abs(fract(phase)-0.5));
    let intensity = max(coverage.x,coverage.y);
    if (intensity <= 0.01) { return base; }
    var color = vec3f(1.5);
    if (!colored) {
        let shift = CameraFrequencyRatio(energy,1e-6);
        color = KelvinToRgb(6500.0*shift)*min(2.0*pow(shift,4.0),30.0);
    }
    let alpha = intensity*select(0.5,0.8,colored);
    let layer = ApplyEmissionSign(vec4f(color,alpha),energy,MaximalExtensionEnabled());
    return AddMaterialLayer(base,layer.rgb,layer.a);
}

// For large transported axes use the same body coefficients for W, dr and
// -p_t. Reconstructing them by subtracting large f32 KS components loses
// the transverse momentum near the horizon.
fn SeededCameraRay(x: vec3f, a: f32, r: f32, angular: vec4f, dr: f32) -> SeparatedInitial {
    let radius = sqrt(r*r+a*a);
    let n = normalize(vec3f(x.x/radius,x.y/r,x.z/radius));
    let w = angular.xyz-dot(n,angular.xyz)*n;
    let j = cross(n,w);
    let ae = a*angular.w;
    let carter = dot(j.xz,j.xz)-ae*ae*n.y*n.y;
    let shifted = j.y-ae;
    return SeparatedInitial(r,n,w,j.y,carter,carter+shifted*shifted,dr,shifted);
}

fn TraceSeparatedGrid(direction: vec3f, uv: vec2f) -> TraceResult {
    var result = TraceResult(vec3f(0),TRACE_STOPPED,0u,0.0,vec4f(0),1.0);
    if (CURVED_MEDIA) { result.accumulated.a = 1.0; }
    let extended = MaximalExtensionEnabled();
    // Like WorldSingleDebug, leave shift and magnification to the sky stages.
    let modeId = i32(blackHole.nativeDebug);
    let debug = select(0,modeId,DIAGNOSTICS_ENABLED && modeId != 4 && modeId != 6);
    let a = blackHole.spin*CONST_M;
    let q = blackHole.charge*CONST_M;
    let q2 = MetricQ2(q);
    let gap = 0.25-(a*a+q2);
    let naked = gap < 0.0;
    let outer = 0.5+sqrt(max(0.0,gap));
    let inner = 0.5-sqrt(max(0.0,gap));
    let sheet = select(1.0,blackHole.extension.y*select(1.0,-1.0,blackHole.massSolar<0.0),extended);
    let mode = i32(blackHole.observerMode);
    var outgoing = mode == -1 && camera.velocity.w > 0.5;
    var x = camera.position.xyz;
    var integral = vec3f(0);
    let seeded = mode == -1 && abs(camera.projection.w)==3.0;
    let rawR = KerrSchildRadius(x,a,sheet);
    let extremalSeed = seeded && gap==0.0 && abs(rawR-0.5)<=0.25;
    let cameraR = select(rawR,0.5+camera.weights.w,extremalSeed);
    var offset = select(0,1,extended && !naked && cameraR<inner);
    if (cameraR==0.0 && !extended) { return result; }
    if (cameraR==0.0 || !SeparatedFinite(vec4f(x,cameraR))) { return InvalidSeparatedRay(); }
    let fade = RadialFade(abs(cameraR)).x;
    let geo = ComputeGeometryScalars(x,a,q,fade,sheet,outgoing);
    var angular = vec4f(0);
    var dr = 0.0;
    var p: vec4f;
    if (mode == -1) {
        let coeff = CausalCameraRay(direction);
        p = GetTetradMomentum(coeff,geo,CameraTetrad());
        if (seeded) {
            angular = camera.rayFrame*coeff;
            dr = dot(camera.radialFrame,coeff);
            p.w = -angular.w;
        }
    } else {
        p = GetObserverMomentum(direction,x,geo,mode);
    }
    if (!SeparatedFinite(p)) { return InvalidSeparatedRay(); }
    if (debug==2 || ReceiverEnergy==0.0) {
        result.status = TRACE_OPAQUE;
        result.accumulated.a = select(1.0,0.0,CURVED_MEDIA);
        if (debug==2) {
            result.accumulated = vec4f(DebugInitialMomentum(p,geo,direction,mode),0);
        }
        return result;
    }
    if (length(x)>SeparatedBoundary()) {
        let entry = EnterCameraRay(x,p,geo,SeparatedBoundary());
        if (entry.escaped) {
            result.direction = entry.direction;
            result.energy = -p.w;
            result.status = TRACE_ESCAPED;
            return FinalizeExtended(result,sheet,offset,naked).ray;
        }
        integral.z = entry.event.w;
        x = entry.event.xyz;
    }
    // Same pre-projection as NPGS RestoreCameraConstants for transported tetrads.
    let extremality = 4.0*(a*a+q2);
    if (mode == -1 && !seeded && geo.f <= 1.0 && abs(a)>=0.25 && extremality>=0.98 && extremality<=1.0 &&
        cameraR>0.25 && cameraR<0.9) {
        let lp = dot(geo.l_up.xyz,p.xyz);
        let p2 = dot(p.xyz,p.xyz);
        let h = fma(-geo.f*(lp-p.w),lp-p.w,fma(-p.w,p.w,p2));
        let d = 2.0*fma(-geo.f*lp,lp-p.w,p2);
        let coefficient = fma(-geo.f*lp,lp,p2);
        let disc = fma(-4.0*coefficient,h,d*d);
        if (disc>=0.0 && d!=0.0) {
            p = vec4f(p.xyz*(1.0-2.0*h/(d+sign(d)*sqrt(disc))),p.w);
        }
    }
    // The null equations are homogeneous in P. For extreme tetrads near
    // the ring, rescale by an exact power of two before squaring P twice.
    // Restore physical units only for the grid and background frequency.
    result.energy = -p.w;
    let magnitude = max(max(abs(p.x),abs(p.y)),max(abs(p.z),abs(p.w)));
    var unit = 1.0;
    if (magnitude > 65536.0) { unit = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u); }
    var initial: SeparatedInitial;
    if (seeded) { initial = SeededCameraRay(x,a,cameraR,angular/unit,dr/unit); }
    else { initial = InitializeSeparatedRay(x,p/unit,a,q2,sheet,outgoing); }
    let r0 = initial.r;
    let n0 = initial.n;
    let w0 = initial.w;
    let e = result.energy/unit;
    let ae = a*e;
    let k = initial.k;
    var o = PhysicalOrbit(initial,a,q2,e);
    let v = (r0*r0+a*a*n0.y*n0.y)*initial.dr;
    if (extremalSeed) {
        // P(1/2) must use the same unrounded offset as the camera seed.
        // P² = v² + ΔK, with the sign fixed by the ingoing/outgoing chart.
        let u = camera.weights.w;
        let signedP = fma(u*u,dot(geo.l_up,p)/unit,select(-v,v,outgoing));
        let absP = sqrt(fma(u*u,max(0.0,k),v*v));
        o.halfP = fma(-e*u,1.0+u,select(absP,-absP,signedP<0.0));
    }
    if (!SeparatedFinite(vec4f(o.b,o.c,k,v))) { return InvalidSeparatedRay(); }
    var dir = select(1.0,-1.0,v>0.0);
    if (v==0.0) {
        let slope = TransportPotential(r0,o).y;
        if (slope==0.0) { return result; }
        dir = sign(slope);
    }
    if (CURVED_MEDIA) { BeginMedia(uv,initial,o,unit,outer,naked); }
    let content = CURVED_MEDIA && (stream.disk || stream.jet || stream.surface!=0.0);
    let bounds = TransportBounds(r0,o);
    let lower = bounds.lower;
    let upper = bounds.upper;
    let hasLower = lower > -SeparatedBoundary();
    let hasUpper = upper < SeparatedBoundary();
    let bounded = hasLower && hasUpper;
    let grid = !GRID_FREE_MEDIA && blackHole.spatialGrid > 0.0;
    let colored = blackHole.spatialGrid == 2.0;
    if (bounded && !grid && !content && debug!=3) { return result; }
    if (lower==upper) { return result; }
    let middle = 0.5*(lower+upper);
    // Stop a finite interval at re-entry into the starting causal region.
    let region = extended && !naked && lower<=inner && upper>=outer;
    let returnDir = select(select(dir,-1.0,r0<=inner),1.0,r0>=outer);
    let returnR = select(inner,outer,returnDir>0.0);
    // With extension off, the next horizon stops a ray. A naked rotating
    // solution can still cross the regular part of the r=0 disk.
    var stop = select(-SeparatedBoundary(),0.0,a==0.0 && !extended);
    if (!extended && !naked) {
        if (r0>outer) { stop = outer; }
        else if (r0>inner) { stop = inner; }
    }
    // Sky-only rays reaching the positive-sheet boundary have no more
    // events. Skip integrating a segment whose endpoint cannot be read.
    if (!grid && !content && debug==0 && !extended && stop>=0.0 && (hasUpper || (dir<0.0 && lower<=stop))) { return result; }
    var zero = 0.0;
    if (e != 0.0) {
        zero = sqrt(max(0.0,select(a*o.shiftedL/e,0.25-o.halfP/e,extremalSeed)));
    }
    // Tag bit 0 marks wide shells, bit 1 selects the red/magenta palette.
    let shells = array<f32,6>(1.06*outer,select(20.0,70.0,colored),0.94*inner,
                              select(-3.0,-70.0,colored),0.0,-10.0);
    if (bounded && !content && debug!=3) {
        // A narrow bound interval can collapse to neighbouring f32 values.
        // If it contains no surface there is no visible event to integrate.
        var visible = false;
        for (var i=0; i<6; i++) {
            visible = visible || (lower<=shells[i] && shells[i]<=upper);
        }
        if (!visible) { return result; }
    }
    let detail = max(1.0,game.quality);
    // delta = (aE)² − L² − Carter = B.
    let delta = o.b;
    let frequency = PolarFrequency(ae*ae,delta,initial.carter,n0.y);
    let rotating = !CURVED_MEDIA && frequency>0.0;
    var arc = AngularArc(n0,w0,0);
    var chart = select(1.0,-1.0,outgoing);
    var r = r0;
    var turns = 0u;
    // Per monotone leg: six chart/map cuts, six grid shells, inner horizon,
    // r=0, surface, and endpoint. At most two turns before re-entry.
    for (var event=0; ; event++) {
        if (event>=3*(6+6+4)) { return InvalidSeparatedRay(); }
        let end = select(lower,upper,dir>0.0);
        var next = end;
        var terminate = false;
        if (!extended && stop > -SeparatedBoundary() && dir<0.0 && end<=stop) { next = stop; terminate = true; }
        if (bounded && region && turns>0u && dir==returnDir && dir*(returnR-r)>=0.0) {
            next = returnR;
            terminate = true;
        }
        // Each monotone leg has at most one crossing of each radius.
        // Split also at chart boundaries and at the two radial fade edges.
        var side = select(0.0,1.0,hasLower);
        if (hasUpper && (!hasLower || r>middle || (r==middle && dir>0.0))) { side = -1.0; }
        let root = select(upper,lower,side>0.0);
        let useWell = bounds.width>0.0 && bounds.center>lower && bounds.center<upper &&
                      bounds.width<0.25*max(1.0,abs(bounds.center)) && !bounded;
        let split = 0.5*(root+bounds.center);
        let cuts = array<f32,6>(-100.0,100.0,-zero,zero,middle,split);
        for (var i=0; i<6; i++) {
            if ((i==2 || i==3) && zero==0.0) { continue; }
            if (i==4 && !bounded) { continue; }
            if (i==5 && (!useWell || side==0.0)) { continue; }
            let cut = cuts[i];
            if (dir*(cut-r)>0.0 && dir*(cut-next)<0.0) { next = cut; terminate = false; }
        }
        // Split at an actual change of material universe or sign. Samples
        // on either side always use a single radial branch and KS chart.
        if (content) {
            if (extended && !naked && dir<0.0 && r>inner && next<inner) {
                next = inner;
                terminate = false;
            }
            if (r*next<0.0) { next = 0.0; terminate = false; }
            let surface = stream.surface;
            if (surface!=0.0 && dir*(surface-r)>0.0 && dir*(surface-next)<=0.0 &&
                MediaUniverse(offset)) {
                next = surface;
                terminate = true;
            }
        }
        var hit = -1;
        if (grid) {
            for (var i=0; i<6; i++) {
                if ((i==0 && naked && colored) || (i==2 && (naked || inner==0.0)) ||
                    (i==4 && (a==0.0 || end==0.0)) || (i==5 && colored)) { continue; }
                let shell = shells[i];
                if (dir*(shell-r)>0.0 && dir*(shell-next)<=0.0) {
                    if (next != shell) { terminate = false; }
                    next = shell;
                    hit = i;
                }
            }
        }
        // At a double zero the affine integral diverges. All intervening
        // radius queries have already been consumed.
        if (next==end && abs(end)<SeparatedBoundary() && TransportPotential(end,o).y==0.0) { break; }
        if (next != r) {
            let mid = 0.5*(r+next);
            let far = abs(mid)>100.0;
            let branch = select(1.0,-1.0,TransportP(mid,o)<0.0);
            let newChart = select(branch*dir,1.0,far);
            if (newChart != chart) {
                integral += vec3f(0,(newChart-chart)*TransportShift(r,r==root && side!=0.0,o));
                chart = newChart;
            }
            var center = 0.0;
            var width = max(0.1,sqrt(abs(o.b))/max(abs(e),max(1e-20,1e-6*length(p.xyz/unit))));
            if (useWell && (side==0.0 || side*(mid-split)>0.0)) {
                side = 0.0;
                center = bounds.center;
                width = bounds.width;
            }
            let mapping = TransportMapFor(root,side,center,width,o,bounds.offsets);
            let volume = CURVED_MEDIA && debug!=3 && MediaUniverse(offset) &&
                         min(r,next)<stream.range.y && max(r,next)>stream.range.x;
            var color = result.accumulated;
            let segment = TransportSegment(r,next,branch,far,mapping,o,detail,rotating,integral,volume,&color);
            if (segment.x>0.0) { return InvalidSeparatedRay(); }
            result.accumulated = color;
            if (MaterialOpaque(color)) { result.status = TRACE_OPAQUE; return result; }
            integral += segment;
            if (!SeparatedFinite(vec4f(integral,0))) { return InvalidSeparatedRay(); }
        }
        let surfaceHit = content && terminate && next==stream.surface && stream.surface!=0.0 &&
                           MediaUniverse(offset);
        if (extended && !naked && dir<0.0 && r>inner && next<=inner) { offset++; }
        r = next;
        let escape = abs(r)==SeparatedBoundary();
        if (debug==3) {
            if (escape || terminate) { break; }
        } else if (hit>=0 || surfaceHit || escape) {
            if (CURVED_MEDIA) {
                arc = StreamAngular(integral.x,o);
                if (stream.failed) { return InvalidSeparatedRay(); }
            } else if (rotating) {
                let count = AngularSteps(integral.x,frequency,detail);
                if (count==0) { return InvalidSeparatedRay(); }
                arc = EquatorialArc(arc.n,arc.w,integral.x,ae*ae,delta,o.l,count);
            } else {
                arc = AdvanceAngular(arc.n,arc.w,integral.x,ae,detail);
            }
            if (all(arc.n==vec3f(0))) { return InvalidSeparatedRay(); }
            var readout = integral.yz+vec2f(0,a*ae*arc.polar);
            if (!CURVED_MEDIA) {
                integral.x = 0.0;
                integral.z = readout.y;
            }
            if (chart<0.0) { readout += 2.0*TransportShift(r,r==end,o); }
            if (!SeparatedFinite(vec4f(readout,0,0))) { return InvalidSeparatedRay(); }
            let n = normalize(TransportRotate(arc.n,readout.x));
            if (surfaceHit) {
                result.accumulated = ReadDenseSurface(result.accumulated,n,readout.y,o);
                if (!SeparatedFinite(result.accumulated)) { return InvalidSeparatedRay(); }
                result.status = TRACE_OPAQUE;
                return result;
            }
            if (escape) {
                var w = TransportRotate(arc.w,readout.x);
                w -= dot(n,w)*n;
                let rr = r*r+a*a;
                let radialP = TransportP(r,o);
                let speed = -dir*sqrt(max(0.0,radialP*radialP-rr*k));
                let radial = (r*speed-a*a*n.y*w.y)/(r*r+a*a*n.y*n.y);
                result.direction = normalize(-(w+radial*n)/vec3f(sqrt(rr),r,sqrt(rr)));
                if (!SeparatedFinite(vec4f(result.direction,result.energy)) || all(result.direction==vec3f(0))) {
                    return InvalidSeparatedRay();
                }
                result.status = TRACE_ESCAPED;
                return FinalizeExtended(result,dir,offset,naked).ray;
            }
            let tag = u32(hit) | select(0u,16u,dir>0.0) | (turns<<5u);
            if (r==0.0) {
                result.accumulated = TransportDisk(result.accumulated,n,a,result.energy,tag,colored);
            } else {
                result.accumulated = DrawGridEvent(result.accumulated,n,r,readout.y,a,q2,result.energy,unit*o.l,tag,colored);
            }
            if (!SeparatedFinite(result.accumulated)) { return InvalidSeparatedRay(); }
            if (MaterialOpaque(result.accumulated)) { result.status = TRACE_OPAQUE; return result; }
        }
        if (terminate) { break; }
        if (r==end) {
            turns++;
            if (bounded && !region && turns>=2u) { break; }
            dir = -dir;
        }
    }
    // The plan uses the total Mino interval across all radial legs. An
    // analytic spherical rotation without intermediate reads takes no steps.
    if (debug==3 && (a!=0.0 || grid || content)) {
        let count = AngularSteps(integral.x,sqrt(dot(w0,w0)+ae*ae),detail);
        if (count==0) { return InvalidSeparatedRay(); }
        result.steps = u32(count);
    }
    if (debug==1) {
        let captured = !extended && !naked && r==stop;
        let color = select(vec3f(0,0.3,0.3),vec3f(0,0.5,0),captured);
        result.accumulated = AddMaterialLayer(result.accumulated,color,1.0);
        result.status = TRACE_OPAQUE;
    }
    return result;
}
