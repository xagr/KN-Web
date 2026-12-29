// Exterior specialization of NPGS BeginGridRadiusQueries / DrawGridEvent.
// Two shells, each crossed at most once per radial leg. Store all crossings,
// including those between lines. Four 20-byte hits + count = 84 bytes.
struct GridPhaseHit {
    u: f32, v: f32, widthU: f32, widthV: f32, tag: u32,
};
struct GridPhaseRay {
    count: i32, hits: array<GridPhaseHit,4>,
};
@group(0) @binding(4) var<storage,read_write> gridPhases: array<GridPhaseRay>;
var<private> phasePixel: u32 = 0xffffffffu;
var<private> phaseCount: i32 = 0;

fn RecordGridPhase(phase: vec2f, width: vec2f, tag: u32) {
    if (phasePixel == 0xffffffffu || phaseCount < 0) { return; }
    if (phaseCount == 4 || any((bitcast<vec4u>(vec4f(phase,width)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u))) {
        phaseCount = -1;
        return;
    }
    gridPhases[phasePixel].hits[phaseCount] = GridPhaseHit(phase.x,phase.y,width.x,width.y,tag);
    phaseCount++;
}

// Ingoing minus outgoing KS azimuth and time. Use the regular outward
// solution on the descending leg, then restore the ingoing chart analytically.
// The two endpoints lie strictly outside the horizon and inside the fade.
fn GridChartShift(r: f32, o: SeparatedOrbit) -> vec2f {
    let gap = sqrt(max(0.0,0.25-(o.a*o.a+o.q2)));
    let x = r-0.5;
    var primitive = -2.0/x;
    if (gap > 0.0) { primitive = log((x-gap)/(x+gap))/gap; }
    return vec2f(o.a*primitive+2.0*atan2(o.a,r),
                 log((x-gap)*(x+gap))+(0.5-o.q2)*primitive);
}

// Keep KN-Web's GridColor / GridColorSimple shell radii, ZAMO, palette,
// density and opacity. No interpolation of momentum is needed: E and L
// are conserved, and a circular emitter measures (E - omega L) / lapse.
fn DrawGridEvent(base: vec4f, n: vec3f, r: f32, time: f32, o: SeparatedOrbit,
                 energy: f32, tag: u32, colored: bool) -> vec4f {
    let radius = sqrt(r*r+o.a*o.a);
    let x = vec3f(radius,r,radius)*n;
    let q = blackHole.charge*CONST_M;
    let omega = GetZamoOmega(r,o.a,q,x.y);
    let rotation = GetZamoOmega(r,o.a,q,select(1.0,0.0,colored))*blackHole.blackHoleTime;
    let phi = atan2(x.z,select(1.0,x.x,abs(x.x)+abs(x.z)>1e-12))+omega*time+rotation;
    let cosine = clamp(n.y,-1.0,1.0);
    let phase = vec2f(phi*(12.0/kPi),acos(cosine)*(select(12.0,13.0,colored)/kPi));
    let distance = length(x);
    let line = select(clamp(0.001*distance,0.01,0.1),clamp(0.002*min(20.0,distance),0.01,0.15),colored);
    let width = vec2f(line/max(0.005,sqrt(1.0-cosine*cosine)),line);
    RecordGridPhase(phase,width,tag);
    let coverage = 1.0-smoothstep(vec2f(0),width,abs(fract(phase)-0.5));
    let intensity = max(coverage.x,coverage.y);
    if (intensity <= 0.01) { return base; }

    let emitted = energy*(1.0-omega*o.L);
    var color: vec3f;
    if (colored) {
        color = vec3f(0,0.6,select(0.0,0.6,(tag & 1u) != 0u));
        if (emitted < 0.0) { color = vec3f(0); }
    } else {
        let rr = r*r+o.a*o.a;
        let delta = rr-r+o.q2;
        let sigma = r*r+o.a*o.a*cosine*cosine;
        let lapse = sqrt(max(1e-9,delta*sigma/(rr*rr-delta*o.a*o.a*(1.0-cosine*cosine))));
        let shift = 1.0/max(1e-6,abs(emitted)/lapse);
        color = KelvinToRgb(6500.0*shift)*min(1.5*pow(shift,4.0),20.0);
    }
    let alpha = intensity*select(0.5,0.8,colored);
    return base+vec4f(color,1.0)*(alpha*(1.0-base.a));
}

fn TraceSeparatedGrid(direction: vec3f) -> TraceResult {
    let mode = i32(blackHole.observerMode);
    let ray = StartSeparated(camera.position.xyz,direction,blackHole.spin,blackHole.charge,mode,camera.velocity.xyz);
    var result = ray.result;
    if (result.status != TRACE_STOPPED) { return result; }
    let colored = blackHole.spatialGrid == 2.0;
    if (ray.trapped) {
        // No exterior branch for a bound/negative-energy photon. Retain the
        // original solver for these rays and prohibit phase interpolation.
        phaseCount = -1;
        return TraceGridRay(camera.position.xyz,direction,blackHole.spin,blackHole.charge,game.quality,
            mode,camera.velocity.xyz,ObserverTetrad(),i32(blackHole.spatialGrid),blackHole.blackHoleTime);
    }
    let inner = 1.06*ray.horizon;
    let outer = select(20.0,70.0,colored);
    let o = ray.orbit;
    var inward = ray.v > 0.0;
    if (o.root > outer || (!inward && ray.r >= outer)) { return FinishSeparated(ray,game.quality); }
    let detail = max(1.0,game.quality);
    var r = min(ray.r,100.0);
    var distance = EntryDistance(ray.r,ray.v,o);
    var integral = vec3f(0,0,ray.time);
    if (ray.r > 100.0) { integral += FarSegment(ray.r,r,0.0,o,detail); }
    var arc = AngularArc(ray.n,ray.w,0.0);
    // Split the quadrature at the requested radii. Each event consumes its
    // Mino interval once. Retain the angular cursor through a radial turn.
    loop {
        var next = 100.0;
        if (inward) {
            if (r > outer && outer >= o.root) { next = outer; }
            else if (r > inner && inner >= o.root) { next = inner; }
            else if (ray.captured) { return result; }
            else { next = o.root; }
        } else if (r < inner) { next = inner; }
        else if (r < outer) { next = outer; }
        let nextDistance = max(0.0,next-o.root);
        if (inward && next < 2.0) {
            integral += NearSegment(next,r,nextDistance,o,detail);
            let shift = GridChartShift(next,o)-GridChartShift(r,o);
            integral += vec3f(0,shift);
        } else {
            integral += NearSegment(r,next,distance,o,detail);
        }
        if (next == 100.0) { break; }
        if (next == outer || next == inner) {
            arc = AdvanceAngular(arc.n,arc.w,integral.x,o.a,detail);
            integral.x = 0.0;
            integral.z += o.a*o.a*arc.polar;
            let cs = cos(integral.y);
            let sn = sin(integral.y);
            let n = normalize(vec3f(cs*arc.n.x+sn*arc.n.z,arc.n.y,-sn*arc.n.x+cs*arc.n.z));
            let tag = select(0u,1u,next==outer) | select(16u,0u,inward);
            result.accumulated = DrawGridEvent(result.accumulated,n,next,integral.z,o,result.energy,tag,colored);
            if (result.accumulated.a > 0.99) { result.status = TRACE_OPAQUE; return result; }
        }
        if (next == o.root) { inward = false; }
        r = next;
        distance = nextDistance;
    }
    integral += FarSegment(100.0,TRACE_BOUNDARY,0.0,o,detail);
    result.direction = SeparatedSky(arc.n,arc.w,integral.xy,o,detail);
    result.status = TRACE_ESCAPED;
    return result;
}

// As in NPGS, the prepass traces even/even full-size pixels. Half-size
// uniforms also halve TAA jitter, so ScreenDirection sees the same offset.
@fragment
fn fs_grid_prepass(input: VertexOutput) -> PrepassOutput {
    let pixel = vec2u(input.position.xy);
    let stride = max(1u,u32(game.resolution.x));
    let index = pixel.y*stride+pixel.x;
    if (index < arrayLength(&gridPhases)) { phasePixel = index; }
    let uv = (vec2f(pixel)*2.0+0.5)/(game.resolution*2.0);
    let ray = TraceSeparatedGrid(ScreenDirection(vec2f(uv.x,1.0-uv.y)));
    if (index < arrayLength(&gridPhases)) { gridPhases[index].count = phaseCount; }
    return EncodeTrace(ray);
}

// Only test corners with nonzero interpolation weight. Never take fract
// before constructing the interval: a line can lie between two clear samples.
fn GridPhaseNeedsTrace(ids: vec4u, corners: u32) -> bool {
    let capacity = arrayLength(&gridPhases);
    if (ids.x >= capacity) { return true; }
    let count = gridPhases[ids.x].count;
    if (count < 0 || count > 4) { return true; }
    for (var c=1u; c<corners; c++) {
        if (ids[c] >= capacity || gridPhases[ids[c]].count != count) { return true; }
    }
    for (var i=0; i<count; i++) {
        let first = gridPhases[ids.x].hits[i];
        var lo = vec2f(first.u,first.v);
        var hi = lo;
        var width = vec2f(first.widthU,first.widthV);
        for (var c=1u; c<corners; c++) {
            let hit = gridPhases[ids[c]].hits[i];
            if (hit.tag != first.tag) { return true; }
            lo = min(lo,vec2f(hit.u,hit.v));
            hi = max(hi,vec2f(hit.u,hit.v));
            width = max(width,vec2f(hit.widthU,hit.widthV));
        }
        if (any(ceil(lo-width-0.5) <= floor(hi+width-0.5))) { return true; }
    }
    return false;
}

fn GridSample(pixel: vec2u, data: ptr<function,PrepassOutput>) -> bool {
    let size = textureDimensions(prepassDistortion);
    let base = pixel/2u;
    let offset = pixel%2u;
    if (any(base+offset >= size)) { return false; }
    let coords = array<vec2u,4>(base,base+select(vec2u(0,1),vec2u(1,0),offset.x==1u),
                                 base+vec2u(0,1),base+vec2u(1,1));
    let corners = 1u << (offset.x+offset.y);
    var ids = vec4u(0);
    var samples: array<vec4f,4>;
    var distortion = vec3f(0);
    var volume = vec4f(0);
    for (var i=0u; i<corners; i++) {
        let p = coords[i];
        ids[i] = p.y*size.x+p.x;
        let d = textureLoad(prepassDistortion,p,0);
        for (var j=0u; j<i; j++) {
            if (abs(samples[j].w-d.w)>0.1 || GeometryEdge(samples[j],d)) { return false; }
        }
        samples[i] = d;
        distortion += d.xyz;
        volume += textureLoad(prepassVolumetric,p,0);
    }
    if (corners > 1u && GridPhaseNeedsTrace(ids,corners)) { return false; }
    *data = PrepassOutput(vec4f(distortion/f32(corners),samples[0].w),volume/f32(corners));
    return true;
}

@fragment
fn fs_grid_composite(input: VertexOutput) -> @location(0) vec4f {
    let uv = input.position.xy/game.resolution;
    var data: PrepassOutput;
    if (blackHole.fullTrace > 0.5 || !GridSample(vec2u(input.position.xy),&data)) {
        data = EncodeTrace(TraceSeparatedGrid(ScreenDirection(vec2f(uv.x,1.0-uv.y))));
    }
    let shift = length(data.distortion.xyz);
    return CompositeLens(input.uv,uv,data,data.distortion.xyz/(shift+1e-9),shift);
}
