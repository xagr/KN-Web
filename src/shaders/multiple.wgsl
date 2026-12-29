// npgs WorldScene_binary + BlackHole/BinaryMotion. Cartesian outgoing KS,
// xyz,ct with signature +++-. The two metric terms share a single ray.
// Static systems extend the same inverse-metric sum to up to four terms.
override ORBITING: bool = false;
struct Member {
    center: vec3<f32>, mass: f32,
    spin: vec3<f32>, q2: f32,
};
struct SystemArgs {
    count: f32, time: f32, radius: f32, totalMass: f32,
    members: array<Member,4>,
};
struct Worldline {
    start: f32, end: f32, finalMass: f32, finalSpin: f32,
    samples: array<vec4<f32>>, // relative position xz, velocity xz at unit M intervals
};
@group(0) @binding(4) var<uniform> systemArgs: SystemArgs;
@group(0) @binding(5) var<storage,read> orbit: Worldline;

fn OrbitSample(t: f32) -> vec4<f32> {
    if (t >= orbit.end) { return vec4<f32>(0); }
    let time = max(t,orbit.start);
    let i = u32(floor(time)-orbit.start);
    let u = fract(time);
    let a = orbit.samples[i];
    let b = orbit.samples[i+1u];
    // Hermite interpolation. Use the derivative of the same position curve.
    let d = b.xy-a.xy;
    let c2 = 3.0*d-2.0*a.zw-b.zw;
    let c3 = a.zw+b.zw-2.0*d;
    return vec4<f32>(a.xy+u*(a.zw+u*(c2+u*c3)),a.zw+u*(2.0*c2+3.0*u*c3));
}

fn MergerPhase(t: f32) -> f32 {
    let u = saturate(1.0+(t-orbit.end)/16.0);
    return u*u*u*(10.0+u*(-15.0+6.0*u));
}

struct Motion {
    body: Member, velocity: vec3<f32>, scale: f32,
};
struct BinaryEpoch {
    first: Motion, second: Motion, earliest: f32,
};
struct Source {
    center: vec3<f32>, time: f32, velocity: vec3<f32>, spin: f32,
};

fn RetardedSource(x: vec3<f32>, initial: vec4<f32>, side: f32, time: f32, distance: f32) -> Source {
    let offset = vec3<f32>(initial.x,0,initial.y);
    let delta = x-offset;
    let r = length(delta);
    // One retarded-time correction per member. Difference of squared
    // distances avoids cancellation of the orbit at large camera distances.
    let lag = (dot(offset,offset)-2.0*dot(x,offset))/max(1e-12,r+distance)
        / (1.0-dot(delta.xz,initial.zw)/max(r,1e-12));
    let t = time-lag;
    let jet = side*OrbitSample(t);
    let center = jet.xy+jet.zw*(distance+lag);
    let spin = mix(0.15,orbit.finalSpin,MergerPhase(t));
    return Source(vec3<f32>(center.x,0,center.y),t,vec3<f32>(jet.z,0,jet.w),spin);
}

fn NearWeight(x: vec3<f32>, source: Source, mass: f32) -> f32 {
    let offset = x-source.center;
    let v = source.velocity;
    let parallel = dot(offset,v);
    let distance = sqrt(dot(offset,offset)+parallel*parallel/max(1.0-dot(v,v),1e-12));
    return smoothstep(5.0,10.0,distance/mass);
}

fn Epoch(x: vec4<f32>) -> BinaryEpoch {
    if (!ORBITING) { return BinaryEpoch(); }
    let distance = length(x.xyz);
    let t = x.w-distance;
    let jet = OrbitSample(t);
    let first = RetardedSource(x.xyz,0.5*jet,0.5,t,distance);
    let second = RetardedSource(x.xyz,-0.5*jet,-0.5,t,distance);
    let phase = MergerPhase(t);
    let mass = 0.5*mix(1.0,orbit.finalMass,phase);
    let scale = 1.0+phase;

    // NPGS FilterNumericalMotion, stationary barycenter. Apply the same
    // filter to both members and leave the region between them untouched.
    let rate = length(jet.zw)/max(length(jet.xy),1e-12);
    let power = distance*rate/3.14159265;
    let fourth = power*power*power*power;
    let extent = max(length(first.center),length(second.center));
    let far = smoothstep(extent,2.0*max(extent,1e-9),distance);
    let near = min(NearWeight(x.xyz,first,mass*scale),NearWeight(x.xyz,second,mass*scale));
    let keep = mix(1.0,1.0/(1.0+fourth*fourth),min(near,far));
    return BinaryEpoch(
        Motion(Member(keep*first.center,mass,vec3<f32>(0,first.spin,0),0),keep*first.velocity,scale),
        Motion(Member(keep*second.center,mass,vec3<f32>(0,second.spin,0),0),keep*second.velocity,scale),
        min(t,min(first.time,second.time)));
}

fn MemberMotion(i: u32, epoch: BinaryEpoch) -> Motion {
    if (!ORBITING) { return Motion(systemArgs.members[i],vec3<f32>(0),1.0); }
    if (i==0u) { return epoch.first; }
    return epoch.second;
}

struct LocalField {
    position: vec3<f32>, r: f32,
    localNull: vec3<f32>, f: f32,
    nullVector: vec4<f32>,
    velocity: vec3<f32>, gamma: f32,
    spin: vec3<f32>, boost: f32,
    invSigma: f32, invD: f32, mass: f32, fade: f32,
};
fn FieldAt(position: vec3<f32>, motion: Motion, frozen: f32) -> LocalField {
    let body = motion.body;
    let v = motion.velocity;
    let gamma = inverseSqrt(1.0-dot(v,v));
    let boost = gamma*gamma/(gamma+1.0);
    let offset = position-body.center;
    let x = offset+boost*v*dot(v,offset);
    let a = body.spin;
    let a2 = dot(a,a);
    let axial = dot(a,x);
    let h = 0.5*(dot(x,x)-a2);
    let root = sqrt(h*h+axial*axial);
    let radial = select(axial*axial/max(root-h,1e-30),h+root,h>=0.0);
    let r = sqrt(max(radial,1e-24*body.mass*body.mass));
    let invSigma = 1.0/(r*r+axial*axial/(r*r));
    let invD = 1.0/(r*r+a2);
    let local = (r*x+cross(a,x)+a*(axial/r))*invD;
    let vn = dot(v,local);
    let l = vec4<f32>(local+(boost*vn+gamma)*v,gamma*(1.0+vn));
    var fade = frozen;
    if (frozen < 0.0) {
        fade = 1.0-smoothstep(100.0,501.0,length(x)/(2.0*body.mass*motion.scale));
    }
    let f = (2.0*body.mass*r-body.q2)*invSigma*fade;
    return LocalField(x,r,local,f,l,v,gamma,a,boost,invSigma,invD,body.mass,fade);
}

// Contract the null-vector Jacobian with P in the instantaneous rest frame,
// then boost the force back. Acceleration terms are omitted as in npgs.
fn HamiltonTerm(p: vec4<f32>, field: LocalField) -> State {
    let x = field.position;
    let v = field.velocity;
    let a = field.spin;
    let r = field.r;
    let axial = dot(a,x);
    let gradR = (r*r*x+axial*a)*(field.invSigma/r);
    let gradSigma = 2.0*((dot(x,x)-dot(a,a))*x+2.0*axial*a)*field.invSigma;
    let gradF = (2.0*field.mass*field.fade*gradR-field.f*gradSigma)*field.invSigma;
    let q = p.xyz+(field.boost*dot(v,p.xyz)+field.gamma*p.w)*v;
    let qa = dot(q,a);
    let gradL = (r*q+cross(q,a)+(qa/r)*a+
        (dot(q,x)-qa*axial/(r*r)-2.0*r*dot(q,field.localNull))*gradR)*field.invD;
    let lp = dot(field.nullVector,p);
    var force = 0.5*lp*lp*gradF+field.f*lp*gradL;
    force += field.boost*v*dot(v,force);
    return State(-field.f*lp*field.nullVector,vec4<f32>(force,-dot(v,force)));
}

fn StageDerivative(s: State, fade: vec4<f32>) -> State {
    let epoch = Epoch(s.X);
    var k = State(vec4<f32>(s.P.xyz,-s.P.w),vec4<f32>(0));
    for (var i=0u;i<u32(systemArgs.count);i++) {
        if (fade[i]==0.0) { continue; }
        let motion = MemberMotion(i,epoch);
        let term = HamiltonTerm(s.P,FieldAt(s.X.xyz,motion,fade[i]));
        k.X += term.X;
        k.P += term.P;
    }
    return k;
}

// Spatial covectors are orthogonal to a static observer. Orthonormalize
// with g^ij, then reconstruct the unit time covector via its Schur complement.
fn CameraCovector(x: vec4<f32>, direction: vec3<f32>) -> vec4<f32> {
    let epoch = Epoch(x);
    var spatial = mat3x3<f32>(vec3<f32>(1,0,0),vec3<f32>(0,1,0),vec3<f32>(0,0,1));
    var temporal = vec4<f32>(0,0,0,-1);
    for (var i=0u;i<u32(systemArgs.count);i++) {
        let field = FieldAt(x.xyz,MemberMotion(i,epoch),-1.0);
        let l = field.nullVector;
        spatial -= field.f*mat3x3<f32>(l.x*l.xyz,l.y*l.xyz,l.z*l.xyz);
        temporal -= field.f*l.w*l;
    }
    var axes = mat3x3<f32>();
    for (var i=0u;i<3u;i++) {
        var axis = vec3<f32>(0);
        axis[i] = 1.0;
        for (var j=0u;j<i;j++) { axis -= dot(axis,spatial*axes[j])*axes[j]; }
        let norm = dot(axis,spatial*axis);
        if (!(norm>0.0)) { return vec4<f32>(0); }
        axes[i] = axis*inverseSqrt(norm);
    }
    let b = transpose(axes)*temporal.xyz;
    let lapse = inverseSqrt(dot(b,b)-temporal.w);
    return vec4<f32>(axes*(b*lapse-direction),-lapse);
}

fn TraceSystem(direction: vec3<f32>, debug: i32) -> TraceResult {
    var result = TraceResult(vec3<f32>(0),TRACE_STOPPED,0u,0.0,vec4<f32>(0),1.0);
    var x = vec4<f32>(camera.position.xyz,systemArgs.time);
    let radius = systemArgs.radius;
    if (length(x.xyz)>radius) {
        let along = -dot(x.xyz,direction);
        let closest = x.xyz+along*direction;
        let d2 = radius*radius-dot(closest,closest);
        if (along<=0.0 || d2<=0.0) { result.status=TRACE_ESCAPED; result.direction=direction; return result; }
        let halfChord = sqrt(d2);
        x = vec4<f32>(closest-halfChord*direction,x.w-along+halfChord);
    }
    var p = CameraCovector(x,direction);
    if (p.w==0.0) { result.status=TRACE_OPAQUE; result.accumulated.a=1.0; return result; }
    let quality = max(game.quality,0.01);
    let budget = 2048u; // WorldSceneGpu::MaxSteps
    let tolerance = max(6.4e-4/pow(max(1.0,quality),4.0),1.28e-6);
    var previousK4: State;
    var previousDistance = 0.0;
    var previousNorm = 0.0;
    var previousStep = 0.0;
    for (var step=0u; step<budget; step++) {
        result.steps = step;
        let epoch = Epoch(x);
        var fields: array<LocalField,4>;
        var fade = vec4<f32>(0);
        var distance = 1e30;
        var qa = -1.0;
        var qb = 0.0;
        var qc = dot(p.xyz,p.xyz);
        for (var i=0u;i<u32(systemArgs.count);i++) {
            let motion = MemberMotion(i,epoch);
            let field = FieldAt(x.xyz,motion,-1.0);
            let mass = field.mass*motion.scale;
            let disc = mass*mass-dot(field.spin,field.spin)-motion.body.q2;
            if (disc>=0.0 && field.r<mass+sqrt(disc)) {
                if (debug==1) { result.accumulated = vec4<f32>(0,0.3,0.3,1); }
                return result;
            }
            fields[i] = field;
            fade[i] = field.fade;
            let l = field.nullVector;
            let lp = dot(l.xyz,p.xyz);
            qa -= field.f*l.w*l.w;
            qb -= 2.0*field.f*lp*l.w;
            qc -= field.f*lp*lp;
        }
        // Hold spatial momentum fixed and follow the continuous time root.
        let discriminant = fma(-4.0*qa,qc,qb*qb);
        if (!(discriminant>=0.0)) { result.status=TRACE_INVALID; return result; }
        let q = -0.5*(qb+select(-1.0,1.0,qb>=0.0)*sqrt(discriminant));
        let t1 = q/qa;
        let t2 = select(-0.5*qb/qa,qc/q,q!=0.0);
        p.w = select(t2,t1,abs(t1-p.w)<abs(t2-p.w));
        var k = State(vec4<f32>(p.xyz,-p.w),vec4<f32>(0));
        for (var i=0u;i<u32(systemArgs.count);i++) {
            let term = HamiltonTerm(p,fields[i]);
            k.X += term.X;
            k.P += term.P;
        }
        var geometric = 1e30;
        for (var i=0u;i<u32(systemArgs.count);i++) {
            let field = fields[i];
            let v = field.velocity;
            let rate = k.X.xyz+(field.boost*dot(v,k.X.xyz)-field.gamma*k.X.w)*v;
            let ring = length(vec2<f32>(length(field.position.xz)-abs(field.spin.y),field.position.y));
            distance = min(distance,ring);
            geometric = min(geometric,ring/(length(rate)+1e-9));
        }
        let force = length(p.xyz)/(length(k.P.xyz)+1e-15/systemArgs.totalMass);
        var limit = 0.5*min(geometric,force);
        // RK4 / third-order embedded estimate predicts only the next step.
        if (!ORBITING || epoch.earliest>orbit.end+32.0) {
            var predicted = 0.1*geometric;
            if (step>0u) {
                let dx = (previousStep/6.0)*(previousK4.X-k.X);
                let dp = (previousStep/6.0)*(previousK4.P-k.P);
                let error = sqrt(max(dot(dx,dx)/max(previousDistance*previousDistance,1e-20),
                    dot(dp,dp)/max(previousNorm,1e-20)));
                let factor = clamp(0.9*sqrt(sqrt(tolerance/max(error,1e-20))),0.2,2.0);
                predicted = previousStep*factor*clamp(distance/max(previousDistance,1e-10),0.25,1.0)*quality;
            }
            let feedback = select(1.0,smoothstep(32.0,96.0,epoch.earliest-orbit.end),ORBITING);
            limit = mix(limit,min(limit,predicted),feedback);
        }
        let dt = -max(limit,1e-7*systemArgs.totalMass)/quality;
        previousDistance = distance;
        previousNorm = dot(p,p);
        previousStep = -dt;
        var sum = k;
        for (var stage=0u;stage<3u;stage++) {
            let h = select(0.5*dt,dt,stage==2u);
            k = StageDerivative(State(x+h*k.X,p+h*k.P),fade);
            let weight = select(2.0,1.0,stage==2u);
            sum.X += weight*k.X;
            sum.P += weight*k.P;
        }
        previousK4 = k;
        x += (dt/6.0)*sum.X;
        p += (dt/6.0)*sum.P;
        let exponent = vec4<u32>(0x7f800000u);
        if (any((bitcast<vec4<u32>>(x) & exponent)==exponent) ||
            any((bitcast<vec4<u32>>(p) & exponent)==exponent)) {
            result.status = TRACE_INVALID;
            return result;
        }
        if (length(x.xyz)>radius) {
            result.direction = -normalize(p.xyz);
            result.energy = -p.w;
            result.status = TRACE_ESCAPED;
            return result;
        }
    }
    if (debug==1) { result.accumulated = vec4<f32>(0,0.3,0,1); }
    return result;
}

fn TraceScreen(uv: vec2<f32>) -> TraceResult {
    let debug = select(i32(DiagnosticMode()),3,game.debugView==4u);
    return PackDiagnostic(TraceSystem(ScreenDirection(uv),debug),debug,2048.0,blackHole.backShiftMax);
}
