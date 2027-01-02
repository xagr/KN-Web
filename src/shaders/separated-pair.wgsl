// NPGS df895a0 SingleSeparated.glsl. Each vec2f stores (high, low).
// Keep both parts until the final projection onto the separated orbit.
// WGSL has no GLSL precise qualifier. Materialize the rounded f32 bits
// between dependent operations so Metal cannot reassociate away the residual.
// Only negative NaN encodings lie above -infinity in unsigned bit order.
fn PairRound(x: f32) -> f32 {
    return bitcast<f32>(min(bitcast<u32>(x), 0xff800000u));
}

fn PairAdd(a: vec2f, b: vec2f) -> vec2f {
    let s = PairRound(a.x + b.x);
    let v = PairRound(s - a.x);
    var e = PairRound(a.x - PairRound(s - v)) + PairRound(b.x - v);
    e = PairRound(e + (a.y + b.y));
    let t = PairRound(s + e);
    let low = PairRound(e - PairRound(t - s));
    return vec2f(t, low);
}

// 双 float 乘法。
// 输入 a、b 的高低位，返回乘积高低位；
// FMA 保留主乘法的舍入余量。
fn PairMul(a: vec2f, b: vec2f) -> vec2f {
    let p = PairRound(a.x * b.x);
    let e = PairRound(PairRound(fma(a.x, b.x, -p)) + (a.x * b.y + a.y * b.x));
    let s = PairRound(p + e);
    let low = PairRound(e - PairRound(s - p));
    return vec2f(s, low);
}

// 双 float 除法。
// 输入分子 a、非零分母 b，返回经余数修正的商的高低位。
fn PairDiv(a: vec2f, b: vec2f) -> vec2f {
    let q = PairRound(a.x / b.x);
    let residual = PairAdd(a, -PairMul(b, vec2f(q, 0.0)));
    return PairAdd(vec2f(q, 0.0), vec2f((residual.x + residual.y) / b.x, 0.0));
}

// 双 float 平方根。
// 输入非负数 a 的高低位，返回用平方残差修正后的根。
fn PairSqrt(a: vec2f) -> vec2f {
    let q = PairRound(sqrt(a.x));
    if (q == 0.0) { return vec2f(0.0); }
    let residual = PairAdd(a, -PairMul(vec2f(q, 0.0), vec2f(q, 0.0)));
    return PairAdd(vec2f(q, 0.0), vec2f((residual.x + residual.y) / (2.0 * q), 0.0));
}

// 双 float 三维点积。
// 输入每列为一个分量高低位的 a、b，返回标量点积的高低位。
fn PairDot(a: mat3x2f, b: mat3x2f) -> vec2f {
    return PairAdd(PairAdd(PairMul(a[0], b[0]), PairMul(a[1], b[1])), PairMul(a[2], b[2]));
}

// 双 float 向量缩放。
// 输入三维高低位矩阵 a 和标量 b，返回逐分量乘积。
fn PairScale(a: mat3x2f, b: vec2f) -> mat3x2f {
    return mat3x2f(PairMul(a[0], b), PairMul(a[1], b), PairMul(a[2], b));
}

// 双 float 三维向量相加。
// 输入高低位矩阵 a、b，返回逐分量的补偿和。
fn PairVectorAdd(a: mat3x2f, b: mat3x2f) -> mat3x2f {
    return mat3x2f(PairAdd(a[0], b[0]), PairAdd(a[1], b[1]), PairAdd(a[2], b[2]));
}

struct SeparatedInitial {
    r: f32, n: vec3f, w: vec3f, l: f32, carter: f32, k: f32, dr: f32, shiftedL: f32,
};

// KN-Web supplies the KS covector for every camera, including tetrads.
fn InitializeSeparatedRay(X: vec3f, P: vec4f, af: f32, qf: f32, side: f32, outgoing: bool) -> SeparatedInitial {
    let one = vec2f(1.0, 0.0);
    let two = vec2f(2.0, 0.0);
    let a = vec2f(af, 0.0);
    let q = vec2f(qf, 0.0);
    let energy = vec2f(-P.w, 0.0);
    let x = mat3x2f(vec2f(X.x, 0.0), vec2f(X.y, 0.0), vec2f(X.z, 0.0));
    var p = mat3x2f(vec2f(P.x, 0.0), vec2f(P.y, 0.0), vec2f(P.z, 0.0));
    let a2 = PairMul(a, a);
    let y2 = PairMul(x[1], x[1]);
    let b = PairAdd(PairDot(x, x), -a2);
    let det = PairSqrt(PairAdd(PairMul(b, b), PairMul(vec2f(4.0, 0.0), PairMul(a2, y2))));

    // 按 b 的符号选等价根式，避免近盘面时 b+sqrt(b²+4a²y²) 相消。
    var r2: vec2f;
    if (b.x >= 0.0) {
        r2 = PairMul(vec2f(0.5, 0.0), PairAdd(b, det));
    } else {
        r2 = PairDiv(PairMul(two, PairMul(a2, y2)), PairAdd(det, -b));
    }
    let rd = PairSqrt(r2) * side;
    let chart = vec2f(select(1.0, -1.0, outgoing), 0.0);
    let radius2 = PairAdd(r2, a2);
    let radius = PairSqrt(radius2);
    var cosine: vec2f;
    if (rd.x == 0.0) {
        let face = select(1.0, -1.0, (bitcast<u32>(X.y) & 0x80000000u) != 0u);
        cosine = vec2f(side * face * sqrt(max(0.0, 1.0 - dot(X.xz, X.xz) / (af * af))), 0.0);
    } else {
        cosine = PairDiv(x[1], rd);
    }
    let n = mat3x2f(PairDiv(x[0], radius), cosine, PairDiv(x[2], radius));
    let sigma = PairAdd(r2, PairMul(a2, PairMul(n[1], n[1])));
    let f = PairMul(PairDiv(PairAdd(rd, -q), sigma), vec2f(RadialFade(abs(rd.x)).x, 0.0));
    let cr = PairMul(chart, rd);
    let l =
        mat3x2f(PairDiv(PairAdd(PairMul(cr, x[0]), -PairMul(a, x[2])), radius2), PairMul(chart, cosine),
               PairDiv(PairAdd(PairMul(cr, x[2]), PairMul(a, x[0])), radius2));

    // 先把初始动量投到类光约束；f<0 时先平移椭球中心，再缩放，避免选错二次根。
    if (f.x < 0.0) {
        let oneF = PairAdd(one, -f);
        let center = PairScale(l, PairDiv(PairMul(f, energy), oneF));
        let v = PairVectorAdd(p, center * -1.0);
        let lv = PairDot(l, v);
        let norm = PairAdd(PairDot(v, v), -PairMul(f, PairMul(lv, lv)));
        let scale = PairDiv(energy * sign(energy.x), PairSqrt(PairMul(oneF, norm)));
        p = PairVectorAdd(center, PairScale(v, scale));
    } else {
        let lp = PairDot(l, p);
        let p2 = PairDot(p, p);
        let lpe = PairAdd(lp, energy);
        let h = PairAdd(PairAdd(p2, -PairMul(energy, energy)), -PairMul(f, PairMul(lpe, lpe)));
        if (f.x > 1.0 && abs(P.w) < 0.001 * length(P.xyz)) {
            // 沿类光约束的空间法向修正，零能时也不会塌到零动量解。
            let normal = PairVectorAdd(p, PairScale(l, -PairMul(f, lpe)));
            let norm = PairDot(normal, normal);
            let ln = PairDot(l, normal);
            let coefficient = PairAdd(norm, -PairMul(f, PairMul(ln, ln)));
            let derivative = PairMul(two, norm);
            let disc = PairAdd(PairMul(derivative, derivative), -PairMul(vec2f(4.0, 0.0), PairMul(coefficient, h)));
            if (disc.x >= 0.0 && derivative.x != 0.0) {
                let denominator = PairAdd(derivative, PairSqrt(disc) * sign(derivative.x));
                p = PairVectorAdd(p, PairScale(normal, -PairDiv(PairMul(two, h), denominator)));
            }
        } else {
            let derivative = PairMul(two, PairAdd(p2, -PairMul(f, PairMul(lp, lpe))));
            let coefficient = PairAdd(p2, -PairMul(f, PairMul(lp, lp)));
            let disc = PairAdd(PairMul(derivative, derivative), -PairMul(vec2f(4.0, 0.0), PairMul(coefficient, h)));
            if (disc.x >= 0.0 && derivative.x != 0.0) {
                let denominator = PairAdd(derivative, PairSqrt(disc) * sign(derivative.x));
                p = PairScale(p, PairAdd(one, -PairDiv(PairMul(two, h), denominator)));
            }
        }
    }

    // 扣除法向分量后，W 位于单位球面的切平面；J=N×W 给出轴向角动量。
    var w = mat3x2f(PairMul(p[0], radius), PairMul(p[1], rd), PairMul(p[2], radius));
    w = PairVectorAdd(w, PairScale(n, -PairDot(n, w)));
    let j =
        mat3x2f(PairAdd(PairMul(n[1], w[2]), -PairMul(n[2], w[1])), PairAdd(PairMul(n[2], w[0]), -PairMul(n[0], w[2])),
               PairAdd(PairMul(n[0], w[1]), -PairMul(n[1], w[0])));

    // Carter=Jx²+Jz²−a²E²Ny²，K=Carter+(L−aE)²。
    let carter = PairAdd(PairAdd(PairMul(j[0], j[0]), PairMul(j[2], j[2])),
                          -PairMul(PairMul(a2, PairMul(energy, energy)), PairMul(n[1], n[1])));
    let shiftedL = PairAdd(j[1], -PairMul(a, energy));
    let k = PairAdd(carter, PairMul(shiftedL, shiftedL));
    let up = PairVectorAdd(p, PairScale(l, -PairMul(f, PairAdd(PairDot(l, p), energy))));
    var gradient =
        mat3x2f(PairDiv(PairMul(rd, x[0]), radius2), cosine, PairDiv(PairMul(rd, x[2]), radius2));
    gradient = PairScale(gradient, PairDiv(radius2, sigma));
    return SeparatedInitial(rd.x, vec3f(n[0].x, n[1].x, n[2].x), vec3f(w[0].x, w[1].x, w[2].x),
                            j[1].x, carter.x, k.x, PairDot(gradient, up).x, shiftedL.x);
}

struct TransportOrbit {
    a: f32, q2: f32, e: f32, l: f32, k: f32, b: f32, c: f32, shiftedL: f32,
};

fn PhysicalOrbit(initial: SeparatedInitial, a: f32, q2: f32, e: f32) -> TransportOrbit {
    let ae = a*e;
    // Retain the compensated difference all the way to the radial solver.
    // L and aE may round to the same f32 near the ring.
    return TransportOrbit(a,q2,e,initial.l,initial.k,-2.0*ae*initial.shiftedL-initial.k,
                          -(a*a*initial.carter+q2*initial.k),initial.shiftedL);
}

fn RadialHalfP(o: TransportOrbit) -> f32 {
    return fma(o.a, fma(o.a, o.e, -o.l), 0.25 * o.e);
}

fn NearRayPotential(r: f32, o: TransportOrbit) -> f32 {
    let u = r - 0.5;
    if (abs(u) > 0.25 || abs(o.a * o.a + o.q2 - 0.25) > 0.005) {
        let value = fma(fma(fma(o.e * o.e, r * r, o.b), r, o.k), r, o.c);
        let scale = o.e * o.e * r * r * r * r + abs(o.b) * r * r + abs(o.k * r) + abs(o.c);
        let derivative = fma(4.0 * o.e * o.e * r * r + 2.0 * o.b, r, o.k);
        if (abs(value) > 8e-6 * scale || abs(derivative) * max(abs(r), 1e-3) > 0.01 * scale) { return value; }
        // 临界势垒的符号不能由已舍入的四次式系数决定。
        let rr = PairMul(vec2f(r, 0), vec2f(r, 0));
        let aa = PairMul(vec2f(o.a, 0), vec2f(o.a, 0));
        let radialP = PairAdd(PairMul(vec2f(o.e, 0), PairAdd(rr, aa)), -PairMul(vec2f(o.a, 0), vec2f(o.l, 0)));
        let delta = PairAdd(PairAdd(rr, aa), PairAdd(vec2f(o.q2, 0), vec2f(-r, 0)));
        return PairAdd(PairMul(radialP, radialP), -PairMul(delta, vec2f(o.k, 0))).x;
    }
    let p = fma(o.e * u, 1.0 + u, RadialHalfP(o));
    let delta = fma(u, u, fma(o.a, o.a, o.q2 - 0.25));
    return fma(-delta, o.k, p * p);
}

fn FarRadialPotential(r: f32, o: TransportOrbit) -> vec2f {
    let fade = RadialFade(abs(r));
    let mass = (r - o.q2) * fade.x;
    let slope = fade.x + (r - o.q2) * sign(r) * fade.y;
    return vec2f(fma(fma(o.e * o.e, r * r, o.b), r * r, o.c + o.q2 * o.k + o.k * mass),
                 fma(4.0 * o.e * o.e * r * r + 2.0 * o.b, r, o.k * slope));
}

fn FarBoundPotential(r: f32, o: TransportOrbit) -> f32 {
    let value = FarRadialPotential(r, o).x;
    let scale = o.e * o.e * r * r * r * r + abs(o.b) * r * r + abs(o.k) * (abs(r) + abs(o.q2));
    if (abs(value) > 8e-6 * scale) { return value; }

    let width = PairAdd(vec2f(SeparatedBoundary(), 0.0), vec2f(-100.0, 0.0));
    let u = PairDiv(PairAdd(vec2f(abs(r), 0.0), vec2f(-100.0, 0.0)), width);
    let v = PairDiv(PairAdd(vec2f(SeparatedBoundary(), 0.0), vec2f(-abs(r), 0.0)), width);
    let u2 = PairMul(u, u);
    let v2 = PairMul(v, v);
    var tail = PairAdd(PairMul(v2, v2), PairMul(vec2f(7.0, 0.0), PairMul(u, PairMul(v2, v))));
    tail = PairAdd(tail, PairMul(vec2f(13.277911376015, 0.0), PairMul(u2, v2)));
    tail = PairAdd(tail, PairMul(vec2f(22.129852293358, 0.0), PairMul(PairMul(u2, u), v)));
    tail = PairAdd(tail, PairMul(vec2f(2.523722642619, 0.0), PairMul(u2, u2)));
    let fade = PairMul(PairMul(v2, v), tail);
    let rr = PairAdd(PairMul(vec2f(r, 0.0), vec2f(r, 0.0)), PairMul(vec2f(o.a, 0.0), vec2f(o.a, 0.0)));
    let p = PairAdd(PairMul(vec2f(o.e, 0.0), rr), -PairMul(vec2f(o.a, 0.0), vec2f(o.l, 0.0)));
    let delta = PairAdd(rr, -PairMul(PairAdd(vec2f(r, 0.0), vec2f(-o.q2, 0.0)), fade));
    return PairAdd(PairMul(p, p), -PairMul(delta, vec2f(o.k, 0.0))).x;
}

// Examine both tails of the faded potential. Bracket stationary points
// first so a narrow forbidden interval cannot hide between sample radii.
fn ExtendFarBounds(cameraR: f32, o: TransportOrbit, initial: vec2f) -> vec2f {
    let bound = abs(o.b)*10000.0 + abs(o.c+o.q2*o.k) + abs(o.k)*(100.0+abs(o.q2));
    if (o.e*o.e*1e8 > bound) { return initial; }
    var bounds = initial;
    for (var index=0; index<2; index++) {
        let side = select(-1.0,1.0,index==1);
        var previous = 100.0;
        var last = previous;
        var previousSlope = side*FarRadialPotential(side*previous,o).y;
        for (var cell=1; cell<=64; cell++) {
            let radius = mix(100.0,SeparatedBoundary(),f32(cell)/64.0);
            let slope = side*FarRadialPotential(side*radius,o).y;
            let bracket = (slope<0.0) != (previousSlope<0.0);
            var stationary = radius;
            if (bracket) {
                var lo = previous;
                var hi = radius;
                for (var j=0; j<26; j++) {
                    let mid = 0.5*(lo+hi);
                    let value = side*FarRadialPotential(side*mid,o).y;
                    if ((value<0.0)==(previousSlope<0.0)) { lo = mid; }
                    else { hi = mid; }
                }
                stationary = 0.5*(lo+hi);
            }
            if (bracket || cell==64) {
                let pieces = select(1,2,bracket && cell==64);
                for (var piece=0; piece<pieces; piece++) {
                    let end = select(stationary,radius,piece==1);
                    var lo = last;
                    var hi = end;
                    let left = FarBoundPotential(side*lo,o);
                    let right = FarBoundPotential(side*hi,o);
                    if ((left<0.0)!=(right<0.0)) {
                        for (var j=0; j<28; j++) {
                            let mid = 0.5*(lo+hi);
                            let value = FarBoundPotential(side*mid,o);
                            if ((value<0.0)==(left<0.0)) { lo = mid; }
                            else { hi = mid; }
                        }
                        let root = side*0.5*(lo+hi);
                        if (root<=cameraR) { bounds.x = max(bounds.x,root); }
                        if (root>=cameraR) { bounds.y = min(bounds.y,root); }
                    }
                    last = end;
                }
            }
            previous = radius;
            previousSlope = slope;
        }
    }
    return bounds;
}
