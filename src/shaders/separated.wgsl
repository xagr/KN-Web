// NPGS SingleSeparated.glsl, positive-r exterior. Shared by the sky and grid passes.
// Divide the covector by E for the integration; keep the physical frequency
// for EncodeTrace. Mino time runs backwards from the ingoing KS camera.
// Bound work per numerical arc, including the residual polar arc. A failed
// solve is invalid, never truncated to a plausible-looking sky direction.
const MAX_ANGULAR_STEPS = 16384;
const MAX_RADIAL_PANELS = 2048;

fn SeparatedFinite(v: vec4f) -> bool {
    return all((bitcast<vec4u>(v) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}

fn InvalidSeparatedRay() -> TraceResult {
    return TraceResult(vec3f(0),TRACE_INVALID,0u,0.0,vec4f(0),1.0);
}

struct SeparatedOrbit {
    a: f32, q2: f32, L: f32, K: f32, B: f32,
    physical: TransportOrbit,
    root: f32, derivative: f32, critical: f32, minimum: f32,
};

fn SeparatedBoundary() -> f32 {
    if (!CURVED_MEDIA) { return TRACE_BOUNDARY; }
    var radius = TRACE_BOUNDARY;
    if (emission.control.x > 0.5) { radius = max(radius,emission.geometry.y+1.0); }
    if (emission.control.y > 0.5) { radius = max(radius,30.0*emission.geometry.x+1.0); }
    if (emission.starControl.y > 0.5) { radius = max(radius,abs(emission.starSurface.x)+1.0); }
    return radius;
}

fn RadialFade(r: f32) -> vec2f {
    return RadialFadeAt(r,SeparatedBoundary());
}

// Solve barriers with the unscaled constants returned by Pair arithmetic.
// Normalize R only after its sign is fixed, as the exterior integrals use E=1.
fn RadialPotential(r: f32, o: SeparatedOrbit) -> vec2f {
    let orbit = o.physical;
    let e2 = orbit.e*orbit.e;
    // The exterior Newton estimate can overshoot the fade sphere for E≈0.
    // Outside it the mass is zero. Never extrapolate the fade polynomial.
    if (r>TRACE_BOUNDARY) { return FarRadialPotential(r,orbit)/e2; }
    if (r>100.0) { return vec2f(FarBoundPotential(r,orbit),FarRadialPotential(r,orbit).y)/e2; }
    return vec2f(NearRayPotential(r,orbit),fma(4.0*e2*r*r+2.0*orbit.b,r,orbit.k))/e2;
}

// Only the outer allowed interval can reach the sky. The last stationary
// point of the near quartic lies above its inflection point. Beyond 100 Rs
// the derivative of the faded mass also enters the turning point solve.
fn OuterOrbit(inputOrbit: SeparatedOrbit, horizon: f32, cameraR: f32) -> SeparatedOrbit {
    var o = inputOrbit;
    let far = ExtendFarBounds(cameraR,o.physical,vec2f(0,TRACE_BOUNDARY));
    if (far.y<TRACE_BOUNDARY) {
        // The camera lies inside a closed interval, with no path to the sky.
        o.critical = far.y;
        return o;
    }
    if (far.x>0.0) {
        o.root = far.x;
        o.derivative = RadialPotential(o.root,o).y;
        return o;
    }
    let inflection = sqrt(max(0.0,-o.B/6.0));
    if (inflection <= horizon && RadialPotential(horizon,o).y >= 0.0) { return o; }
    if (o.K >= 8.0*inflection*inflection*inflection) { return o; }
    var c = sqrt(-0.5*o.B);
    for (var i=0; i<10; i++) {
        let d = fma(4.0*c*c+2.0*o.B,c,o.K)/(12.0*c*c+2.0*o.B);
        c -= d;
        if (abs(d) < 2e-7*c) { break; }
    }
    if (c <= horizon) { return o; }
    o.critical = c;
    // A minimum beyond the sphere is unreachable if the boundary itself
    // is forbidden. The outer root need not be constructed in this case.
    if (c>=TRACE_BOUNDARY && FarBoundPotential(TRACE_BOUNDARY,o.physical)<=0.0) { return o; }
    o.minimum = RadialPotential(c,o).x;
    if (o.minimum >= 0.0) { return o; }
    // ExtremalFactorRoots: Delta=(r-1/2)² splits the quartic into two
    // quadratics. Keep the outer root's offset for its small derivative.
    if (horizon == 0.5 && c < 100.0) {
        let b = sqrt(o.K)-1.0;
        let h = fma(o.a,o.a-o.L,0.25);
        let disc = b*b-4.0*h;
        if (disc > 0.0) {
            var u = 0.5*(b+sqrt(disc));
            if (b < 0.0) { u = -2.0*h/(sqrt(disc)-b); }
            if (u > 0.0 && 0.5+u <= 100.0) {
                o.root = 0.5+u;
                o.derivative = 2.0*sqrt(o.K)*u*sqrt(disc);
                return o;
            }
        }
    }
    // Quadratic estimate bounds the outer zero from above (positive cubic
    // and quartic remainder). Newton converges even for close root pairs.
    var r = c + sqrt(-o.minimum/(6.0*c*c+o.B));
    for (var i=0; i<12; i++) {
        let potential = RadialPotential(r,o);
        if (potential.y <= 0.0) { break; }
        let d = potential.x/potential.y;
        r -= d;
        if (abs(d) < 1e-7*r) { break; }
    }
    o.root = r;
    o.derivative = RadialPotential(r,o).y;
    return o;
}

const GAUSS_NODES = array<f32,8>(-0.9602898564975362,-0.7966664774136267,-0.5255324099163290,-0.1834346424956498,
                                  0.1834346424956498,0.5255324099163290,0.7966664774136267,0.9602898564975362);
const GAUSS_WEIGHTS = array<f32,8>(0.1012285362903763,0.2223810344533745,0.3137066458778873,0.3626837833783620,
                                    0.3626837833783620,0.3137066458778873,0.2223810344533745,0.1012285362903763);

// SharedFarNode in the ingoing chart, also valid in the KN interior of
// the fade sphere. Rationalize P-sqrt(R) on the outward tracing leg.
fn RadialRates(r: f32, mass: f32, velocity: f32, o: SeparatedOrbit) -> vec3f {
    let rr = r*r + o.a*o.a;
    let p = fma(r-0.5,r+0.5,fma(o.a,o.a-o.L,0.25));
    var f: f32;
    if (velocity < 0.0) { f = o.K/(p-velocity); }
    else {
        let delta = select(rr-mass,(r-0.5)*(r-0.5)+(o.a*o.a+o.q2-0.25),r<=100.0);
        f = (p+velocity)/delta;
    }
    // Mino parameter, dragging and KS time (polar time is accumulated separately).
    // The sky-only path uses just xy, allowing all time work to fold away.
    return vec3f(1.0,o.a*(mass*f-o.a*o.L)/rr,rr*f+o.a*(o.L-o.a));
}

fn RootQuotient(x: f32, o: SeparatedOrbit) -> f32 {
    return o.derivative + x*(6.0*o.root*o.root+o.B+x*(4.0*o.root+x));
}

// NearRayPiece. The sinh² map removes the square-root singularity.
// For an outward ray without a root the tan map resolves the large-r
// tail, with a second sinh map around any shallow positive minimum.
fn NearSegment(ra: f32, rb: f32, entryDistance: f32, o: SeparatedOrbit, quality: f32) -> vec3f {
    let rooted = o.root > 0.0;
    var scale = sqrt(1.0+abs(o.B));
    var width = 0.0;
    var center = 0.0;
    var ta: f32;
    var tb: f32;
    if (rooted) {
        scale = o.derivative/max(abs(6.0*o.root*o.root+o.B),1.0);
        ta = asinh(sqrt(entryDistance/scale));
        tb = asinh(sqrt(max(0.0,rb-o.root)/scale));
    } else {
        ta = atan(ra/scale);
        tb = atan(rb/scale);
        let c = o.critical;
        if (c > 0.0 && c < rb) {
            let v = o.minimum;
            width = sqrt(max(0.0,v/(6.0*c*c+o.B)))/(scale+c*c/scale);
            center = atan(c/scale);
            if (width > 0.0) {
                ta = asinh((ta-center)/width);
                tb = asinh((tb-center)/width);
            }
        }
    }
    let panels = i32(ceil(select(8.0,2.0,o.root>16.0)*quality));
    let h = (tb-ta)/f32(panels);
    let direction = sign(ra-rb);
    var sum = vec3f(0);
    var compensation = vec3f(0);
    for (var i=0; i<panels; i++) {
        let middle = ta+(f32(i)+0.5)*h;
        for (var j=0; j<8; j++) {
            let z = middle+0.5*h*GAUSS_NODES[j];
            var r: f32;
            var speed: f32;
            var weight: f32;
            if (rooted) {
                let sh = sinh(z);
                let x = scale*sh*sh;
                r = o.root+x;
                let g = RootQuotient(x,o);
                speed = sqrt(x*g);
                weight = 2.0*sqrt((scale+x)/g);
            } else {
                var t = z;
                var jacobian = 1.0;
                if (width > 0.0) {
                    t = center+width*sinh(z);
                    jacobian = width*cosh(z);
                }
                r = scale*tan(t);
                speed = sqrt(NearRayPotential(r,o.physical))/o.physical.e;
                weight = jacobian*(scale+r*r/scale)/speed;
            }
            let rate = RadialRates(r,r-o.q2,direction*speed,o);
            let term = GAUSS_WEIGHTS[j]*weight*rate-compensation;
            let next = sum+term;
            compensation = (next-sum)-term;
            sum = next;
        }
    }
    // Integrate the exact -dr part of KS time analytically (RadiusReadPoint).
    return -0.5*abs(h)*sum-vec3f(0,0,rb-ra);
}

// Evaluate the mass divided difference by its derivative at tiny distances.
fn FarRootQuotient(r: f32, x: f32, o: SeparatedOrbit) -> f32 {
    let fade = RadialFade(r);
    var slope = fade.y;
    if (x > 0.01) { slope = (fade.x-RadialFade(o.root).x)/x; }
    return (r+o.root)*(r*r+o.root*o.root+o.B)+o.K*(fade.x+(o.root-o.q2)*slope);
}

// FarRaySegment. Use the half-angle coordinate when the turn is nearby.
fn FarSegment(ra: f32, rb: f32, entryV: f32, o: SeparatedOrbit, quality: f32) -> vec3f {
    let rooted = o.root > 0.5*min(ra,rb);
    let radii = vec2f(ra,rb);
    var limits = 1.0/radii;
    if (rooted) {
        limits = sqrt(max(vec2f(0),(radii-o.root)/(radii+o.root)));
        if (entryV != 0.0 && abs(ra-o.root) < 0.01*ra) {
            let g = FarRootQuotient(ra,ra-o.root,o);
            limits.x = abs(entryV)*inverseSqrt(g*(ra+o.root));
        }
    }
    let panels = i32(ceil(2.0*quality));
    let h = (limits.y-limits.x)/f32(panels);
    let direction = sign(ra-rb);
    var sum = vec3f(0);
    for (var i=0; i<panels; i++) {
        let middle = limits.x+(f32(i)+0.5)*h;
        for (var j=0; j<8; j++) {
            let t = middle+0.5*h*GAUSS_NODES[j];
            var r: f32;
            var speed: f32;
            var weight: f32;
            if (rooted) {
                let den = 1.0-t*t;
                let x = 2.0*o.root*t*t/den;
                r = o.root+x;
                let g = FarRootQuotient(r,x,o);
                speed = sqrt(x*g);
                weight = sqrt(8.0*o.root/(den*den*den*g));
            } else {
                r = 1.0/t;
                speed = sqrt(FarRadialPotential(r,o.physical).x)/o.physical.e;
                weight = r*r/speed;
            }
            let rate = RadialRates(r,(r-o.q2)*RadialFade(r).x,direction*speed,o);
            sum += GAUSS_WEIGHTS[j]*weight*rate;
        }
    }
    // Integrate the exact -dr part of KS time analytically (RadiusReadPoint).
    return -0.5*abs(h)*sum-vec3f(0,0,rb-ra);
}

fn AngularAcceleration(n: vec3f, a2: f32, norm: f32) -> vec3f {
    return vec3f(0,a2*n.y,0)-(norm+2.0*a2*n.y*n.y)*n;
}

// SharedAngularStep and SeparatedFullEndpoint. W points towards the
// observer, hence both integrated gamma and phase are signed.
struct AngularArc {
    n: vec3f, w: vec3f, polar: f32,
};

// NPGS allocates 32 RKN steps per radian at quality 1. Guard the
// floating-point estimate before conversion, including NaN and infinity.
fn AngularSteps(gamma: f32, speed: f32, quality: f32) -> i32 {
    let requested = 32.0*abs(gamma)*speed*quality;
    if (!(requested <= f32(MAX_ANGULAR_STEPS))) { return 0; }
    return max(40,i32(ceil(requested)));
}

fn AngularStep(start: AngularArc, h: f32, a2: f32, norm: f32) -> AngularArc {
    var n = start.n;
    var w = start.w;
    var polar = start.polar;
    let k1 = AngularAcceleration(n,a2,norm);
    let midpoint = n+0.5*h*w+0.125*h*h*k1;
    let k2 = AngularAcceleration(midpoint,a2,norm);
    let end = n+h*w+0.5*h*h*k2;
    let k3 = AngularAcceleration(end,a2,norm);
    polar += (h/6.0)*(n.y*n.y+4.0*midpoint.y*midpoint.y+end.y*end.y);
    n += h*w+(h*h/6.0)*(k1+2.0*k2);
    w += (h/6.0)*(k1+4.0*k2+k3);
    return AngularArc(n,w,polar);
}

fn AdvanceAngular(n0: vec3f, w0: vec3f, gamma: f32, a: f32, quality: f32) -> AngularArc {
    if (!SeparatedFinite(vec4f(w0,gamma))) { return AngularArc(); }
    var polar = 0.0;
    var n = n0;
    var w = w0;
    let a2 = a*a;
    if (a == 0.0) {
        let speed = length(w);
        if (speed > 0.0) {
            let angle = speed*gamma;
            n = cos(angle)*n0 + sin(angle)/speed*w0;
            w = -speed*sin(angle)*n0 + cos(angle)*w0;
        }
    } else {
        let norm = dot(w,w)-a2*n.y*n.y;
        let count = AngularSteps(gamma,sqrt(dot(w,w)+a2),quality);
        if (count==0) { return AngularArc(); }
        let h = gamma/f32(count);
        for (var i=0; i<count; i++) {
            let next = AngularStep(AngularArc(n,w,polar),h,a2,norm);
            n = next.n;
            w = next.w;
            polar = next.polar;
        }
    }
    if (!SeparatedFinite(vec4f(n,polar)) || !SeparatedFinite(vec4f(w,0))) { return AngularArc(); }
    return AngularArc(n,w,polar);
}

fn SeparatedSky(n0: vec3f, w0: vec3f, integral: vec2f, o: SeparatedOrbit, quality: f32) -> vec3f {
    let arc = AdvanceAngular(n0,w0,integral.x,o.a,quality);
    if (all(arc.n==vec3f(0))) { return vec3f(0); }
    var n = arc.n;
    var w = arc.w;
    let a2 = o.a*o.a;
    let cs = cos(integral.y);
    let sn = sin(integral.y);
    n = normalize(vec3f(cs*n.x+sn*n.z,n.y,-sn*n.x+cs*n.z));
    w = vec3f(cs*w.x+sn*w.z,w.y,-sn*w.x+cs*w.z);
    w -= dot(n,w)*n;
    let r = TRACE_BOUNDARY;
    let rr = r*r+a2;
    let p = rr-o.a*o.L;
    let v = -sqrt(max(0.0,p*p-rr*o.K));
    let radial = (r*v-a2*n.y*w.y)/(r*r+a2*n.y*n.y);
    return normalize(-(w+radial*n)/vec3f(sqrt(rr),r,sqrt(rr)));
}

struct SeparatedStart {
    result: TraceResult, orbit: SeparatedOrbit,
    n: vec3f, w: vec3f, r: f32, v: f32, horizon: f32, time: f32,
    trapped: bool, captured: bool,
};

fn StartSeparated(origin: vec3f, direction: vec3f, spin: f32, charge: f32,
                  mode: i32, velocity: vec3f) -> SeparatedStart {
    var start: SeparatedStart;
    var result = TraceResult(vec3f(0),TRACE_STOPPED,0u,0.0,vec4f(0),1.0);
    let a = spin*CONST_M;
    let q = charge*CONST_M;
    let q2 = MetricQ2(q);
    var x = origin;
    if (length(origin) > TRACE_BOUNDARY) {
        let b = dot(origin,direction);
        let closest = origin-b*direction;
        let d = (TRACE_BOUNDARY-1.0)*(TRACE_BOUNDARY-1.0)-dot(closest,closest);
        if (b >= 0.0 || d < 0.0) {
            start.result = TraceResult(direction,TRACE_ESCAPED,0u,0.0,vec4f(0),1.0);
            return start;
        }
        start.time = b+sqrt(d);
        x = closest-sqrt(d)*direction;
    }
    let fade = RadialFade(KerrSchildRadius(x,a,1.0)).x;
    let geo = ComputeGeometryScalars(x,a,q,fade,1.0,false);
    let p = GetObserverMomentum(direction,vec4f(x,0),a,q,fade,1.0,false,mode,velocity);
    if (all(p == vec4f(114514.0)) || (mode == 0 && geo.f >= 1.0)) {
        result.status = TRACE_OPAQUE;
        result.accumulated.a = 1.0;
        start.result = result;
        return start;
    }
    result.energy = -p.w;
    start.result = result;
    if (result.energy <= 0.0) { start.trapped = true; return start; }
    let initial = InitializeSeparatedRay(x,p,a,q2,1.0,false);
    let r = initial.r;
    let n = initial.n;
    let w = initial.w/result.energy;
    let l = initial.l/result.energy;
    let e2 = result.energy*result.energy;
    let k = initial.k/e2;
    let physical = PhysicalOrbit(initial,a,q2,result.energy);
    let b = physical.b/e2;
    let v = (r*r+a*a*n.y*n.y)*initial.dr/result.energy;
    if (!SeparatedFinite(vec4f(r,b,physical.c,v)) || !SeparatedFinite(vec4f(w,k))) {
        start.result = InvalidSeparatedRay();
        return start;
    }
    let inward = v > 0.0;
    let horizon = 0.5+sqrt(max(0.0,0.25-(a*a+q2)));
    let o = OuterOrbit(SeparatedOrbit(a,q2,l,k,b,physical,0,0,0,0),horizon,r);
    start.n = n;
    start.w = w;
    start.r = r;
    start.v = v;
    start.horizon = horizon;
    start.orbit = o;
    start.trapped = (o.root > 0.0 && (r < o.critical || o.derivative <= 0.0)) ||
                    (o.critical >= r && o.minimum == 0.0);
    start.captured = inward && o.root <= horizon;
    return start;
}

fn EntryDistance(r: f32, v: f32, o: SeparatedOrbit) -> f32 {
    let distance = max(0.0,min(r,100.0)-o.root);
    if (r <= 100.0 && o.root > 0.0 && distance < 0.01*r) {
        // Recover the sub-ulp distance at a grazing camera from R = v².
        return v*v/RootQuotient(distance,o);
    }
    return distance;
}

fn FinishSeparated(ray: SeparatedStart, quality: f32) -> TraceResult {
    var result = ray.result;
    if (result.status != TRACE_STOPPED || ray.trapped || ray.captured) { return result; }
    let r = ray.r;
    let v = ray.v;
    let inward = v > 0.0;
    let o = ray.orbit;
    let detail = max(quality,1.0);
    if (detail*8.0>f32(MAX_RADIAL_PANELS)) { return InvalidSeparatedRay(); }
    var integral = vec3f(0);
    let start = min(r,100.0);
    if (o.root >= 100.0) {
        if (inward) { integral += FarSegment(r,o.root,v,o,detail); }
        integral += FarSegment(select(r,o.root,inward),TRACE_BOUNDARY,select(v,0.0,inward),o,detail);
    } else {
        if (r > 100.0 && inward) { integral += FarSegment(r,start,0.0,o,detail); }
        if (r < 100.0 || inward) {
            let distance = EntryDistance(r,v,o);
            if (inward) { integral += NearSegment(start,o.root,distance,o,detail); }
            integral += NearSegment(select(start,o.root,inward),100.0,select(distance,0.0,inward),o,detail);
        }
        integral += FarSegment(select(max(r,100.0),100.0,inward),TRACE_BOUNDARY,0.0,o,detail);
    }
    result.direction = SeparatedSky(ray.n,ray.w,integral.xy,o,detail);
    if (!SeparatedFinite(vec4f(result.direction,result.energy)) || all(result.direction==vec3f(0))) {
        return InvalidSeparatedRay();
    }
    result.status = TRACE_ESCAPED;
    return result;
}

fn TraceSeparated(origin: vec3f, direction: vec3f, spin: f32, charge: f32,
                  quality: f32, mode: i32, velocity: vec3f) -> TraceResult {
    return FinishSeparated(StartSeparated(origin,direction,spin,charge,mode,velocity),quality);
}

fn TraceScreen(uv: vec2f) -> TraceResult {
    return TraceSeparated(camera.position.xyz,ScreenDirection(uv),blackHole.spin,blackHole.charge,
                          game.quality,i32(blackHole.observerMode),camera.velocity.xyz);
}
