// Raw diagnostic channels, before the spacelike display hue rotation.
fn DebugInitialMomentum(p: vec4f, geo: KerrGeometry, direction: vec3f, mode: i32) -> vec3f {
    let error = abs(dot(p,RaiseIndex(p,geo)));
    let valid = f32(error < 1e-4*dot(p,p));
    if (SpacelikeCamera() || mode == -1) {
        return vec3f(valid,f32(ReceiverEnergy<0.0),min(1.0,abs(ReceiverEnergy)));
    }
    // In the generating frame the incoming unit momentum points against the view.
    return vec3f(valid,0.5-0.5*direction.xy);
}

fn DebugStepColor(count: u32, maxStep: f32) -> vec4<f32> {
    return vec4<f32>(mix(vec3<f32>(0,0,1),vec3<f32>(1,0,0),f32(count)/maxStep),1);
}
fn DebugShiftColor(shift: f32, maximum: f32) -> vec4<f32> {
    // At maximum=1 the native logarithmic range is 0/0. Use its neutral midpoint.
    if (maximum == 1.0) { return vec4<f32>(0.5,0,0.5,1); }
    return vec4<f32>(mix(vec3<f32>(0,0,1),vec3<f32>(1,0,0),0.5*(log(maximum)+log(shift))/log(maximum)),1);
}
fn DebugMagnification(dDdx: vec3<f32>, dDdy: vec3<f32>, dVdx: vec3<f32>, dVdy: vec3<f32>) -> f32 {
    return length(cross(dVdx,dVdy))/max(length(cross(dDdx,dDdy)),1e-12);
}
