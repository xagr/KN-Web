// Port of BlackHole_common.glsl, sections 4–5.
// Coordinates (x,y,z,t), signature (+++-), spin axis Y, distances in Rs.
const CONST_M: f32 = 0.5;
// 91305ca: signed Q² affects the metric, not the sign of a real electric charge.
// Specialize at pipeline creation so an ordinary ray keeps its original arithmetic.
override IMAGINARY_CHARGE: bool = false;
fn MetricQ2(q: f32) -> f32 {
    return select(q*q,-(q*q),IMAGINARY_CHARGE);
}

struct KerrGeometry {
    r: f32, r2: f32, a2: f32, f: f32,
    grad_r: vec3<f32>, grad_f: vec3<f32>,
    l_up: vec4<f32>, l_down: vec4<f32>,
    inv_r2_a2: f32, inv_den_f: f32, num_f: f32,
};
struct State { X: vec4<f32>, P: vec4<f32> };

fn KerrSchildRadius(p: vec3<f32>, PhysicalSpinA: f32, r_sign: f32) -> f32 {
    if (PhysicalSpinA == 0.0) { return r_sign * length(p); }
    let a2 = PhysicalSpinA * PhysicalSpinA;
    let rho2 = dot(p.xz, p.xz);
    let y2 = p.y * p.y;
    let b = rho2 + y2 - a2;
    let det = sqrt(b * b + 4.0 * a2 * y2);
    var r2: f32;
    if (b >= 0.0) { r2 = 0.5 * (b + det); }
    else { r2 = (2.0 * a2 * y2) / max(1e-20, det - b); }
    return r_sign * sqrt(r2);
}

fn ComputeGeometryScalars(X: vec3<f32>, a: f32, Q: f32, fade: f32, r_sign: f32, outgoing: bool) -> KerrGeometry {
    var geo: KerrGeometry;
    geo.a2 = a * a;
    let dirSign = select(1.0, -1.0, outgoing);
    if (a == 0.0) {
        geo.r = r_sign * length(X);
        geo.r2 = geo.r * geo.r;
        let inv_r = 1.0 / geo.r;
        let inv_r2 = inv_r * inv_r;
        geo.l_up = vec4<f32>(dirSign * X * inv_r, -1.0);
        geo.l_down = vec4<f32>(dirSign * X * inv_r, 1.0);
        geo.num_f = 2.0 * CONST_M * geo.r - MetricQ2(Q);
        geo.f = (2.0 * CONST_M * inv_r - MetricQ2(Q) * inv_r2) * fade;
        geo.inv_r2_a2 = inv_r2;
        geo.inv_den_f = inv_r2 * inv_r2;
        return geo;
    }
    geo.r = KerrSchildRadius(X, a, r_sign);
    geo.r2 = geo.r * geo.r;
    let r3 = geo.r2 * geo.r;
    let z2 = X.y * X.y;
    geo.inv_r2_a2 = 1.0 / (geo.r2 + geo.a2);
    let lx = (dirSign * geo.r * X.x - a * X.z) * geo.inv_r2_a2;
    let ly = dirSign * X.y / geo.r;
    let lz = (dirSign * geo.r * X.z + a * X.x) * geo.inv_r2_a2;
    geo.l_up = vec4<f32>(lx, ly, lz, -1.0);
    geo.l_down = vec4<f32>(lx, ly, lz, 1.0);
    geo.num_f = 2.0 * CONST_M * r3 - MetricQ2(Q) * geo.r2;
    let den_f = geo.r2 * geo.r2 + geo.a2 * z2;
    geo.inv_den_f = 1.0 / max(1e-20, den_f);
    geo.f = geo.num_f * geo.inv_den_f * fade;
    return geo;
}

fn ComputeGeometryGradients(X: vec3<f32>, a: f32, Q: f32, fade: f32, inputGeo: KerrGeometry) -> KerrGeometry {
    var geo = inputGeo;
    let inv_r = 1.0 / geo.r;
    if (a == 0.0) {
        let inv_r2 = inv_r * inv_r;
        geo.grad_r = X * inv_r;
        let df_dr = (-2.0 * CONST_M + 2.0 * MetricQ2(Q) * inv_r) * inv_r2 * fade;
        geo.grad_f = df_dr * geo.grad_r;
        return geo;
    }
    let inv_denom_grad = geo.r * geo.inv_den_f;
    geo.grad_r = vec3<f32>(X.x * geo.r2, X.y * (geo.r2 + geo.a2), X.z * geo.r2) * inv_denom_grad;
    let z2 = X.y * X.y;
    let term_M = -2.0 * CONST_M * geo.r2 * geo.r2 * geo.r;
    let term_Q = 2.0 * MetricQ2(Q) * geo.r2 * geo.r2;
    let term_Ma = 6.0 * CONST_M * geo.a2 * geo.r * z2;
    let term_Qa = -2.0 * MetricQ2(Q) * geo.a2 * z2;
    let df_dr_num_reduced = term_M + term_Q + term_Ma + term_Qa;
    let df_dr = (geo.r * df_dr_num_reduced) * (geo.inv_den_f * geo.inv_den_f);
    let df_dy = -(geo.num_f * 2.0 * geo.a2 * X.y) * (geo.inv_den_f * geo.inv_den_f);
    geo.grad_f = df_dr * geo.grad_r;
    geo.grad_f.y += df_dy;
    geo.grad_f *= fade;
    return geo;
}

fn RaiseIndex(P: vec4<f32>, geo: KerrGeometry) -> vec4<f32> {
    return vec4<f32>(P.xyz, -P.w) - geo.f * dot(geo.l_up, P) * geo.l_up;
}
fn LowerIndex(P: vec4<f32>, geo: KerrGeometry) -> vec4<f32> {
    return vec4<f32>(P.xyz, -P.w) + geo.f * dot(geo.l_down, P) * geo.l_down;
}

// Project on the actual observer U, independently of the orientation of the
// lens. A photon and its signed receiver projection always share the scale.
var<private> ReceiverEnergy: f32 = 1.0;

fn CameraViewDirection(uv: vec2f, fov: f32, resolution: vec2f) -> vec3f {
    if (!SpacelikeCamera()) { return FragUvToDir(uv,fov,resolution); }
    let screen = (2.0*uv-1.0)*vec2f(1.0,resolution.y/resolution.x)*asinh(fov);
    let rho = length(screen);
    if (rho == 0.0) { return vec3f(0,0,-1); }
    return vec3f(screen*(tanh(rho)/rho),-1.0/cosh(rho));
}

// Ordinary timelike directions use world axes. Spacelike lenses and the
// transported frame operate on local screen coordinates until projection.
fn LensDirection(uv: vec2f, size: vec2f) -> vec3f {
    let local = CameraViewDirection(uv,tan(game.fovRadians*0.5),size);
    if (SpacelikeCamera() || blackHole.observerMode == -1.0) { return local; }
    return normalize(local.x*camera.right.xyz+local.y*camera.up.xyz-local.z*camera.forward.xyz);
}

fn CausalCameraRay(view: vec3f) -> vec4f {
    let space = SpacelikeCamera();
    let screen = select(vec4f(1.0,-view.xy,view.z),vec4f(-view.z,-view.xy,1.0),space);
    var coeff = camera.view*screen;
    let scale = camera.projection.z;
    let s = sign(camera.projection.w);
    ReceiverEnergy = -s*coeff.x*scale;
    let axis = camera.boostAxis;
    if (all(axis == vec4f(0))) { return coeff; }

    // The light-cone midpoint has a null direction but no unit observer.
    let u = vec4f(1,0,0,0);
    if (scale == 0.0) {
        return select(camera.view[0].x,sign(axis.w),space)*(u+axis);
    }
    let metric = vec4f(s,1,1,-s);
    let along = dot(metric*coeff,axis)/(-s);
    let transverse = coeff-coeff.x*u-along*axis;
    let norm = max(0.0,dot(metric*transverse,transverse));
    var plus = 0.5*(coeff.x+along);
    var minus = 0.5*(coeff.x-along);
    if (abs(plus)>=abs(minus) && plus!=0.0) { minus = -s*norm/(4.0*plus); }
    else if (minus!=0.0) { plus = -s*norm/(4.0*minus); }
    let beta = sqrt(max(0.0,1.0-scale*scale));
    plus *= 1.0+beta;
    minus *= scale*scale/(1.0+beta);
    coeff = plus*(u+axis)+minus*(u-axis)+scale*transverse;
    let normalization = max(max(abs(coeff.x),abs(coeff.y)),max(abs(coeff.z),abs(coeff.w)));
    ReceiverEnergy /= normalization;
    return coeff/normalization;
}

fn BoostPhotonMomentum(transverse: vec3f, u: f32, h: f32, geo: KerrGeometry) -> vec4f {
    // Recover the smaller null coefficient from their product, including
    // nearly axial rays where 1-abs(u) would round to zero.
    var plus = h+u;
    var minus = h-u;
    if (u < 0.0) { plus = dot(transverse,transverse)/minus; }
    else { minus = dot(transverse,transverse)/plus; }
    plus *= camera.weights.x;
    minus *= camera.weights.y;
    let space = camera.projection.z*transverse+0.5*(plus-minus)*camera.lensAxis.xyz;
    let p = vec4f(space,0.5*(plus+minus));
    return vec4f(space,-p.w)+0.5*geo.f*dot(geo.l_down,p)*geo.l_down;
}

fn FreeFallMomentum(direction: vec3f, x: vec3f, geo: KerrGeometry) -> vec4f {
    var u: vec4f;
    if (geo.f<=0.0) {
        u = vec4f(0,0,0,inverseSqrt(1.0-geo.f));
    } else {
        let rr = geo.r2+geo.a2;
        let mu = x.y/geo.r;
        let sigma = geo.r2+geo.a2*mu*mu;
        let speed = sqrt(geo.f*sigma/rr);
        let gradient = vec3f(geo.r*x.x,rr*mu,geo.r*x.z)/sigma;
        u = RaiseIndex(vec4f((-speed/(1.0+speed))*gradient,-1),geo);
    }
    let local = u+0.5*geo.f*dot(geo.l_down,u)*geo.l_up;
    let time = vec4f(0,0,0,1)-0.5*geo.f*geo.l_up;
    let spatial = vec4f(direction,0)-0.5*geo.f*dot(geo.l_down.xyz,direction)*geo.l_up;
    return LowerIndex(u-spatial-((time+u)/(1.0+local.w))*dot(local.xyz,direction),geo);
}

fn GetObserverMomentum(view: vec3f, x: vec3f, geo: KerrGeometry, mode: i32) -> vec4f {
    let scale = camera.projection.z;
    ReceiverEnergy = scale;
    if (scale == 0.0) { return vec4f(0); }
    if (mode == 1) { return FreeFallMomentum(view,x,geo); }

    let n = camera.lensAxis.xyz;
    let stationary = camera.lensAxis.w != 0.0;
    if (SpacelikeCamera()) {
        let d = -camera.forward.xyz;
        let screen = view.x*camera.right.xyz+view.y*camera.up.xyz;
        let c = camera.projection.y;
        let along = dot(screen,n);
        let h = 1.0-select(along,-along,c<0.0);
        let u = -view.z*c;
        ReceiverEnergy = -u*scale;
        let transverse = cross(n,cross(-h*d-abs(c)*screen,n));
        if (stationary) {
            var sum = h+u;
            if (u<0.0) { sum = dot(transverse,transverse)/(h-u); }
            let pt = u*camera.weights.y;
            return vec4f(scale*transverse+(sum*camera.weights.x+pt)*n,pt);
        }
        return BoostPhotonMomentum(transverse,u,h,geo);
    }
    if (stationary) {
        let delta = view-n;
        let transverse = delta-dot(delta,n)*n;
        let parallel = 0.5*dot(delta,delta)*camera.weights.x-camera.weights.y;
        return vec4f(parallel*n-scale*transverse,-camera.weights.y);
    }
    if (all(n==vec3f(0))) {
        return vec4f(-view,-1)+0.5*geo.f*(1.0-dot(geo.l_down.xyz,view))*geo.l_down;
    }
    return BoostPhotonMomentum(cross(n,cross(-view,n)),-dot(view,n),1.0,geo);
}

struct ObserverTetrad { U: vec4f, e1: vec4f, e2: vec4f, e3: vec4f, outgoing: bool };
fn CameraTetrad() -> ObserverTetrad {
    return ObserverTetrad(camera.observerU,camera.observerE1,camera.observerE2,camera.observerE3,camera.velocity.w>0.5);
}

fn GetTetradMomentum(coeff: vec4f, geo: KerrGeometry, frame: ObserverTetrad) -> vec4f {
    var up = mat4x4f(frame.U,frame.e1,frame.e2,frame.e3)*coeff;
    // Map the physical frame to the faded metric along the principal null
    // vector. By linearity a single correction suffices after mixing axes.
    up += 0.5*camera.weights.z*dot(geo.l_down,up)*geo.l_up;
    return LowerIndex(up,geo);
}

// Outside the integration sphere the observed direction can differ from the
// camera axis. Move along the actual photon, keeping P and its receiver scale.
struct CameraEntry {
    event: vec4f,
    escaped: bool,
    direction: vec3f,
};
fn EnterCameraRay(x: vec3f, p: vec4f, geo: KerrGeometry, boundary: f32) -> CameraEntry {
    let tangent = RaiseIndex(p,geo);
    let speed = length(tangent.xyz);
    let ray = -tangent.xyz/speed;
    let b = dot(x,ray);
    let closest = x-b*ray;
    let delta = boundary*boundary-dot(closest,closest);
    if (b>=0.0 || delta<0.0) { return CameraEntry(vec4f(x,0),true,ray); }
    let halfChord = sqrt(delta);
    return CameraEntry(vec4f(closest-halfChord*ray,(b+halfChord)*tangent.w/speed),false,ray);
}

fn GetDerivativesAnalytic(S: State, a: f32, Q: f32, fade: f32, outgoing: bool, inputGeo: KerrGeometry) -> State {
    let geo = ComputeGeometryGradients(S.X.xyz, a, Q, fade, inputGeo);
    let l_dot_P = dot(geo.l_up.xyz, S.P.xyz) + geo.l_up.w * S.P.w;
    let dX = vec4<f32>(S.P.xyz, -S.P.w) - geo.f * l_dot_P * geo.l_up;
    let grad_A = (-2.0 * geo.r * geo.inv_r2_a2) * geo.inv_r2_a2 * geo.grad_r;
    let dirSign = select(1.0, -1.0, outgoing);
    let rx_az = dirSign * geo.r * S.X.x - a * S.X.z;
    let rz_ax = dirSign * geo.r * S.X.z + a * S.X.x;
    var d_num_lx = dirSign * S.X.x * geo.grad_r;
    d_num_lx.x += dirSign * geo.r;
    d_num_lx.z -= a;
    let grad_lx = geo.inv_r2_a2 * d_num_lx + rx_az * grad_A;
    let grad_ly = dirSign * (geo.r * geo.inv_den_f) * vec3<f32>(-S.X.x * S.X.y, geo.r2 - S.X.y * S.X.y, -S.X.z * S.X.y);
    var d_num_lz = dirSign * S.X.z * geo.grad_r;
    d_num_lz.z += dirSign * geo.r;
    d_num_lz.x += a;
    let grad_lz = geo.inv_r2_a2 * d_num_lz + rz_ax * grad_A;
    let P_dot_grad_l = S.P.x * grad_lx + S.P.y * grad_ly + S.P.z * grad_lz;
    let force = 0.5 * ((l_dot_P * l_dot_P) * geo.grad_f + (2.0 * geo.f * l_dot_P) * P_dot_grad_l);
    return State(dX, vec4<f32>(force, 0.0));
}

fn ApplyHamiltonianCorrection(inputP: vec4<f32>, X: vec4<f32>, E: f32, a: f32, Q: f32, fade: f32, r_sign: f32, outgoing: bool) -> vec4<f32> {
    var P = vec4<f32>(inputP.xyz, -E);
    let geo = ComputeGeometryScalars(X.xyz, a, Q, fade, r_sign, outgoing);
    let L_dot_p_s = dot(geo.l_up.xyz, P.xyz);
    let Pt = P.w;
    let Coeff_A = dot(P.xyz, P.xyz) - geo.f * L_dot_p_s * L_dot_p_s;
    let Coeff_B = 2.0 * geo.f * L_dot_p_s * Pt;
    let Coeff_C = -Pt * Pt * (1.0 + geo.f);
    let disc = Coeff_B * Coeff_B - 4.0 * Coeff_A * Coeff_C;
    if (disc >= 0.0) {
        let sqrtDisc = sqrt(disc);
        let denom = 2.0 * Coeff_A;
        if (abs(denom) > 1e-9) {
            let k1 = (-Coeff_B + sqrtDisc) / denom;
            let k2 = (-Coeff_B - sqrtDisc) / denom;
            let k = select(k2, k1, abs(k1 - 1.0) < abs(k2 - 1.0));
            P = vec4<f32>(P.xyz * mix(k, 1.0, clamp(abs(k - 1.0) / 0.1 - 1.0, 0.0, 1.0)), P.w);
        }
    }
    return P;
}

fn GetIntermediateSign(StartX: vec4<f32>, CurrentX: vec4<f32>, CurrentSign: f32, a: f32) -> f32 {
    if (StartX.y * CurrentX.y < 0.0) {
        let t = StartX.y / (StartX.y - CurrentX.y);
        if (length(mix(StartX.xz, CurrentX.xz, t)) < abs(a)) { return -CurrentSign; }
    }
    return CurrentSign;
}

fn StepGeodesicRK4_Optimized(s0: State, E: f32, dt: f32, a: f32, Q: f32, fade: f32, r_sign: f32, outgoing: bool, k1: State) -> State {
    let s1 = State(s0.X + 0.5 * dt * k1.X, s0.P + 0.5 * dt * k1.P);
    let sign1 = GetIntermediateSign(s0.X, s1.X, r_sign, a);
    let geo1 = ComputeGeometryScalars(s1.X.xyz, a, Q, fade, sign1, outgoing);
    let k2 = GetDerivativesAnalytic(s1, a, Q, fade, outgoing, geo1);
    let s2 = State(s0.X + 0.5 * dt * k2.X, s0.P + 0.5 * dt * k2.P);
    let sign2 = GetIntermediateSign(s0.X, s2.X, r_sign, a);
    let geo2 = ComputeGeometryScalars(s2.X.xyz, a, Q, fade, sign2, outgoing);
    let k3 = GetDerivativesAnalytic(s2, a, Q, fade, outgoing, geo2);
    let s3 = State(s0.X + dt * k3.X, s0.P + dt * k3.P);
    let sign3 = GetIntermediateSign(s0.X, s3.X, r_sign, a);
    let geo3 = ComputeGeometryScalars(s3.X.xyz, a, Q, fade, sign3, outgoing);
    let k4 = GetDerivativesAnalytic(s3, a, Q, fade, outgoing, geo3);
    let finalX = s0.X + (dt / 6.0) * (k1.X + 2.0 * k2.X + 2.0 * k3.X + k4.X);
    var finalP = s0.P + (dt / 6.0) * (k1.P + 2.0 * k2.P + 2.0 * k3.P + k4.P);
    let finalSign = GetIntermediateSign(s0.X, finalX, r_sign, a);
    if (finalSign > 0.0) { finalP = ApplyHamiltonianCorrection(finalP, finalX, E, a, Q, fade, finalSign, outgoing); }
    return State(finalX, finalP);
}
