// NPGS BlackHole_prepass / BlackHole_composite. Native statuses are Sky=1,
// Absorbed/Lost=0, Opaque=3. The zero-energy seam is opaque black.
// Numerical failures retain Web diagnostic -2; exhausted/bound rays use 0.
// Fixed when the pipeline is compiled, so disabled grid branches can be removed.
// -1 preserves the native no-grid/no-near-horizon-pruning mode.
override SPATIAL_GRID_MODE: i32 = 0;
// Keep probes diagnostic-capable by default; production explicitly specializes
// ordinary rendering to false so diagnostic state is absent from the ray loop.
override DIAGNOSTICS_ENABLED: bool = true;
@group(2) @binding(0) var prepassDistortion: texture_2d<f32>;
@group(2) @binding(1) var prepassVolumetric: texture_2d<f32>;
struct PrepassOutput {
    @location(0) distortion: vec4<f32>,
    @location(1) volumetric: vec4<f32>,
};
fn EncodeTrace(ray: TraceResult) -> PrepassOutput {
    if (IsSkyStatus(ray.status)) {
        let opposite = ray.energy*ReceiverEnergy < 0.0;
        let shift = BackgroundFrequencyShift(ray.energy,blackHole.backShiftMax);
        let flag = f32(ray.status)+select(0.0,0.2,opposite);
        return PrepassOutput(vec4f(ray.direction*shift,flag),ray.accumulated);
    }
    if (ray.status == TRACE_OPAQUE) {
        // DEBUG=4 retains its sky direction / shift before becoming opaque.
        let shift = BackgroundFrequencyShift(ray.energy,blackHole.backShiftMax);
        return PrepassOutput(vec4f(ray.direction*shift,3),ray.accumulated);
    }
    if (ray.status == TRACE_INVALID) { return PrepassOutput(vec4f(0,0,0,-2),vec4f(0)); }
    return PrepassOutput(vec4f(0),ray.accumulated);
}
@fragment
fn fs_prepass(input: VertexOutput) -> PrepassOutput {
    // Original: gl_FragCoord / iResolution, then TraceRay flips Y.
    // Resolution is full*0.5, not the rounded attachment extent. Interpolated
    // triangle UVs would stretch odd-sized (and 1-pixel) targets incorrectly.
    let uv = input.position.xy/game.resolution;
    return EncodeTrace(TraceScreen(vec2<f32>(uv.x,1.0-uv.y)));
}

fn GeometryEdge(center: vec4<f32>,neighbor: vec4<f32>) -> bool {
    let flag = round(center.w);
    if (flag >= 2.5 && flag <= 3.5) { return false; }
    return dot(normalize(center.xyz+vec3<f32>(1e-6)),normalize(neighbor.xyz+vec3<f32>(1e-6))) < 0.99;
}
// Explicitly clamp all texelFetch equivalents at borders (GLSL out-of-range
// texelFetch is undefined). Float32 direction/status data is never hardware-filtered.
fn PrepassCoord(p: vec2<i32>) -> vec2<i32> {
    return clamp(p,vec2<i32>(0),vec2<i32>(textureDimensions(prepassDistortion))-vec2<i32>(1));
}
fn DistortionAt(p: vec2<i32>) -> vec4<f32> { return textureLoad(prepassDistortion,PrepassCoord(p),0); }
fn VolumeAt(p: vec2<i32>) -> vec4<f32> { return textureLoad(prepassVolumetric,PrepassCoord(p),0); }
fn ManualBilinearSample(uv: vec2f, data: ptr<function,PrepassOutput>) -> bool {
    let pixel = uv*vec2<f32>(textureDimensions(prepassDistortion))-0.5;
    let p = vec2<i32>(floor(pixel));
    let f = fract(pixel);
    let d00 = DistortionAt(p); let d10 = DistortionAt(p+vec2<i32>(1,0));
    let d01 = DistortionAt(p+vec2<i32>(0,1)); let d11 = DistortionAt(p+vec2<i32>(1,1));
    // The four-neighbor direction test can miss the diagonal tap.
    // Every contributing texel must have the same universe and energy sign.
    if ((f.x>0.0 && d10.w!=d00.w) || (f.y>0.0 && d01.w!=d00.w) ||
        (f.x>0.0 && f.y>0.0 && d11.w!=d00.w)) { return false; }
    let distortion = mix(mix(d00.xyz,d10.xyz,f.x),mix(d01.xyz,d11.xyz,f.x),f.y);
    let volume = mix(mix(VolumeAt(p),VolumeAt(p+vec2<i32>(1,0)),f.x),
        mix(VolumeAt(p+vec2<i32>(0,1)),VolumeAt(p+vec2<i32>(1,1)),f.x),f.y);
    *data = PrepassOutput(vec4f(distortion,d00.w),volume);
    return true;
}
fn NeedsRetrace(uv: vec2<f32>) -> bool {
    let p = vec2<i32>(floor(uv*vec2<f32>(textureDimensions(prepassDistortion))));
    let center = DistortionAt(p);
    let neighbors = array<vec4<f32>,4>(DistortionAt(p+vec2<i32>(-1,0)),DistortionAt(p+vec2<i32>(1,0)),
        DistortionAt(p+vec2<i32>(0,-1)),DistortionAt(p+vec2<i32>(0,1)));
    if (center.w < 0.0) { return true; }
    for (var i=0u; i<4u; i++) {
        if (neighbors[i].w < 0.0 || GeometryEdge(center,neighbors[i])) { return true; }
    }
    return false;
}
@fragment
fn fs_composite(input: VertexOutput) -> @location(0) vec4<f32> {
    // Framebuffer texels are top-left origin; camera UVs remain bottom-left.
    let textureUv = input.position.xy/game.resolution;
    var data: PrepassOutput;
    var direction = vec3<f32>(0);
    var shift = 0.0;
    if (blackHole.fullTrace > 0.5 || NeedsRetrace(textureUv) || !ManualBilinearSample(textureUv,&data)) {
        let ray = TraceScreen(vec2<f32>(textureUv.x,1.0-textureUv.y));
        data = EncodeTrace(ray);
        if (IsSkyStatus(ray.status) || any(ray.direction != vec3<f32>(0))) {
            direction = ray.direction;
            shift = BackgroundFrequencyShift(ray.energy,blackHole.backShiftMax);
        }
    } else {
        shift = length(data.distortion.xyz);
        direction = data.distortion.xyz/(shift+1e-9);
    }
    return CompositeLens(input.uv,textureUv,data,direction,shift);
}

fn CompositeLens(uv: vec2f, textureUv: vec2f, data: PrepassOutput, direction: vec3f, shift: f32) -> vec4f {
    let status = data.distortion.w;
    let isSky = (status > 0.5 && status < 2.5) || status > 3.5;
    let sampleDirection = select(ScreenDirection(uv),direction,isSky && shift > 1e-9);
    // Derivatives are evaluated after divergent retracing reconverges.
    var sky = SampleSceneBackground(sampleDirection,status);
    // The override is uniform: diagnostic derivatives still run after tracing
    // reconverges, and the entire block disappears from ordinary rendering.
    if (DIAGNOSTICS_ENABLED) {
        let view = CameraViewDirection(textureUv,tan(game.fovRadians*0.5),game.resolution);
        let magnification = DebugMagnification(dpdx(direction),dpdy(direction),dpdx(view),dpdy(view));
        if (blackHole.nativeDebug == 6.0 && textureUv.y > 0.5) {
            sky = vec4<f32>(sky.rgb*magnification,sky.a);
        }
    }
    if (status < -1.5) { return vec4<f32>(0.38,0.05,0.28,select(1.0,0.0,game.postEnabled > 0.5)); }
    var color = data.volumetric;
    let transmission = select(1.0-color.a,color.a,CURVED_MEDIA);
    if (isSky && !MaterialOpaque(color)) {
        color += TransmittedSky(sky,shift,transmission,status-round(status) > 0.1);
    }
    return LensColor(color,select(1.0,shift,blackHole.frequencyShift > 0.5));
}
