// Standard readout for fragments, sparse repairs and direct compute.
fn ConsumeChord(base: vec4f, x0: vec4f, x1: vec4f, energy: f32, flags: u32) -> vec4f {
    return IntegrateChord(base,x0,x1,energy,flags);
}
