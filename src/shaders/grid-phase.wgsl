// Record every crossing, including clear samples between lines. A missing or
// incomplete record forces a full query instead of interpolating across it.
struct GridPhaseHit {
    u: f32, v: f32, widthU: f32, widthV: f32, tag: u32,
};
struct GridPhaseRay {
    count: i32, hits: array<GridPhaseHit,PHASE_CAPACITY>,
};
@group(0) @binding(4) var<storage,read_write> gridPhases: array<GridPhaseRay>;
var<private> phasePixel: u32 = 0xffffffffu;
var<private> phaseCount: i32 = 0;

fn RecordGridPhase(phase: vec2f, width: vec2f, tag: u32) {
    if (phasePixel == 0xffffffffu || phaseCount < 0) { return; }
    if (phaseCount == PHASE_CAPACITY || any((bitcast<vec4u>(vec4f(phase,width)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u))) {
        phaseCount = -1;
        return;
    }
    gridPhases[phasePixel].hits[phaseCount] = GridPhaseHit(phase.x,phase.y,width.x,width.y,tag);
    phaseCount++;
}

// Keep KN-Web's GridColor / GridColorSimple shell radii, ZAMO, palette,
// density and opacity. No interpolation of momentum is needed: E and L
// are conserved, and a circular emitter measures (E - omega L) / lapse.
fn DrawGridEvent(base: vec4f, n: vec3f, r: f32, time: f32, a: f32, q2: f32,
                 energy: f32, angularMomentum: f32, tag: u32, colored: bool) -> vec4f {
    let radius = sqrt(r*r+a*a);
    let x = vec3f(radius,r,radius)*n;
    let q = blackHole.charge*CONST_M;
    let omega = GetZamoOmega(r,a,q,x.y);
    let rotation = GetZamoOmega(r,a,q,select(1.0,0.0,colored))*blackHole.blackHoleTime;
    let phi = atan2(x.z,select(1.0,x.x,abs(x.x)+abs(x.z)>1e-12))+omega*time+rotation;
    let cosine = clamp(sign(r)*n.y,-1.0,1.0);
    let phase = vec2f(phi*(12.0/kPi),acos(cosine)*(select(12.0,13.0,colored)/kPi));
    let distance = length(x);
    let line = select(clamp(0.001*distance,0.01,0.1),clamp(0.002*min(20.0,distance),0.01,0.15),colored);
    let width = vec2f(line/max(0.005,sqrt(1.0-cosine*cosine)),line);
    RecordGridPhase(phase,width,tag);
    let coverage = 1.0-smoothstep(vec2f(0),width,abs(fract(phase)-0.5));
    let intensity = max(coverage.x,coverage.y);
    if (intensity <= 0.01) { return base; }

    let emitted = energy-omega*angularMomentum;
    var color: vec3f;
    if (colored) {
        color = vec3f(0,0.6,select(0.0,0.6,(tag & 1u) != 0u));
        if ((tag & 2u) != 0u) { color = vec3f(0.6,0,color.b); }
        if (emitted < 0.0) { color = select(vec3f(0),0.6-color,MaximalExtensionEnabled()); }
    } else {
        let rr = r*r+a*a;
        let delta = rr-r+q2;
        let sigma = r*r+a*a*cosine*cosine;
        let lapse = sqrt(max(1e-9,abs(delta*sigma/(rr*rr-delta*a*a*(1.0-cosine*cosine)))));
        let shift = 1.0/max(1e-6,abs(emitted)/lapse);
        color = KelvinToRgb(6500.0*shift)*min(1.5*pow(shift,4.0),20.0);
    }
    let alpha = intensity*select(0.5,0.8,colored);
    return AddMaterialLayer(base,color,alpha);
}

// Use the same full-size pixel centers and TAA offset in both passes.
// Form the jittered pixel before division to avoid subpixel drift at the ring.
fn GridScreenRay(pixel: vec2u, scale: f32) -> TraceResult {
    let size = scale*game.resolution;
    let center = vec2f(pixel)+0.5;
    let uv = (vec2f(center.x,size.y-center.y)+scale*vec2f(camera.right.w,camera.up.w))/size;
    let local = FragUvToDir(uv,tan(game.fovRadians*0.5),size);
    var direction = local;
    if (blackHole.observerMode != -1.0) {
        direction = normalize(local.x*camera.right.xyz+local.y*camera.up.xyz-local.z*camera.forward.xyz);
    }
    let ray = TraceSeparatedGrid(direction,uv);
    if (DIAGNOSTICS_ENABLED) {
        // SingleSeparated maps planned angular steps N to N / (N + 128).
        var packed = PackDiagnostic(ray,i32(blackHole.nativeDebug),f32(ray.steps)+128.0,blackHole.backShiftMax);
        // In the separated media path alpha is remaining transmission.
        if (packed.status == TRACE_OPAQUE) { packed.accumulated.a = 0.0; }
        return packed;
    }
    return ray;
}
@fragment
fn fs_grid_prepass(input: VertexOutput) -> PrepassOutput {
    let pixel = vec2u(input.position.xy);
    let stride = max(1u,u32(game.resolution.x));
    let index = pixel.y*stride+pixel.x;
    if (blackHole.spatialGrid > 0.0 && index < arrayLength(&gridPhases)) { phasePixel = index; }
    let ray = GridScreenRay(2u*pixel,2.0);
    if (blackHole.spatialGrid > 0.0 && index < arrayLength(&gridPhases)) { gridPhases[index].count = phaseCount; }
    return EncodeTrace(ray);
}

// Only test corners with nonzero interpolation weight. Never take fract
// before constructing the interval: a line can lie between two clear samples.
fn GridPhaseNeedsTrace(ids: vec4u, corners: u32) -> bool {
    let capacity = arrayLength(&gridPhases);
    if (ids.x >= capacity) { return true; }
    let count = gridPhases[ids.x].count;
    if (count < 0 || count > PHASE_CAPACITY) { return true; }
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
        // On the near shell the phase can turn inside the interval. Retrace
        // steep spans even if both samples sit on the same side of a line.
        // Multiple layers through the inner horizon can fold even the
        // far-shell phase back across a line between adjacent samples.
        if (MaximalExtensionEnabled() && count>2 && any(hi-lo > vec2f(0.125))) { return true; }
        if ((first.tag & 1u) == 0u && any(hi-lo > vec2f(0.25))) { return true; }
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
    if (blackHole.spatialGrid > 0.0 && corners > 1u && GridPhaseNeedsTrace(ids,corners)) { return false; }
    *data = PrepassOutput(vec4f(distortion/f32(corners),samples[0].w),volume/f32(corners));
    return true;
}

@fragment
fn fs_grid_composite(input: VertexOutput) -> @location(0) vec4f {
    let uv = input.position.xy/game.resolution;
    var data: PrepassOutput;
    if (DIAGNOSTICS_ENABLED || blackHole.fullTrace > 0.5 || !GridSample(vec2u(input.position.xy),&data)) {
        data = EncodeTrace(GridScreenRay(vec2u(input.position.xy),1.0));
    }
    let shift = length(data.distortion.xyz);
    return CompositeLens(input.uv,uv,data,data.distortion.xyz/(shift+1e-9),shift);
}
