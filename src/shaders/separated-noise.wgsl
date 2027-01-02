// NPGS SingleMaterialNoise.glsl. Explicit LOD is required in divergent
// fragment loops. Repeat addressing connects the two lattice boundaries.
@group(0) @binding(5) var noiseLut: texture_3d<f32>;
@group(0) @binding(6) var noiseSampler: sampler;

fn PerlinNoise(position: vec3f) -> f32 {
    let u = fract(position);
    let coord = (floor(position)+u*u*(3.0-2.0*u)+0.5)/128.0;
    let bytes = textureSampleLevel(noiseLut,noiseSampler,coord,0.0).rg;
    return dot(bytes,vec2f(512,2)/257.0)-1.0;
}

fn PerlinNoise1D(position: f32) -> f32 {
    return PerlinNoise(vec3f(position,19,47));
}
