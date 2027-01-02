@group(1) @binding(0) var<storage, read_write> result: array<vec4<f32>, 36>;

// Read named WGSL fields, not a raw GPU buffer copy. This checks the ABI.
@compute @workgroup_size(1)
fn verify_uniforms() {
    result[0] = vec4<f32>(game.resolution, game.fovRadians, game.time);
    result[1] = vec4<f32>(game.deltaTime, game.quality, f32(game.debugView), game.postEnabled);
    result[2] = vec4<f32>(blackHole.massSolar, blackHole.spin, blackHole.charge, blackHole.observerMode);
    result[3] = vec4<f32>(blackHole.frequencyShift, blackHole.backShiftMax, blackHole.backgroundBrightness, blackHole.fullTrace);
    result[4] = vec4<f32>(blackHole.spatialGrid,blackHole.blackHoleTime,blackHole.nativeDebug,blackHole.reserved1);
    result[5] = blackHole.extension;
    result[6] = camera.position;
    result[7] = camera.forward;
    result[8] = camera.right;
    result[9] = camera.up;
    result[10] = camera.velocity;
    result[11] = camera.observerU;
    result[12] = camera.observerE1;
    result[13] = camera.observerE2;
    result[14] = camera.observerE3;
    result[15] = camera.view[0];
    result[16] = camera.view[1];
    result[17] = camera.view[2];
    result[18] = camera.view[3];
    result[19] = camera.projection;
    result[20] = camera.boostAxis;
    result[21] = camera.rayFrame[0];
    result[22] = camera.rayFrame[1];
    result[23] = camera.rayFrame[2];
    result[24] = camera.rayFrame[3];
    result[25] = camera.radialFrame;
    result[26] = camera.lensAxis;
    result[27] = camera.weights;
    result[28] = emission.geometry;
    result[29] = emission.material;
    result[30] = emission.color;
    result[31] = emission.effects;
    result[32] = emission.jet;
    result[33] = emission.control;
    result[34] = emission.starSurface;
    result[35] = emission.starControl;
}
