fn TraceScreen(uv: vec2<f32>) -> TraceResult {
    let direction = LensDirection(uv+vec2f(camera.right.w,camera.up.w)/game.resolution,game.resolution);
    let frame = CameraTetrad();
    var debug = 0;
    if (DIAGNOSTICS_ENABLED) { debug = i32(blackHole.nativeDebug); }
    let settings = RadiationSettings(emission.geometry,emission.material,emission.color,emission.effects,emission.jet,emission.control);
    let star = DenseStarSettings(emission.starSurface,emission.starControl);
    var ray: TraceResult;
    if (MaximalExtensionEnabled()) {
        ray = TraceExtendedSceneRay(camera.position.xyz,direction,blackHole.spin,blackHole.charge,game.quality,i32(blackHole.observerMode),frame,SPATIAL_GRID_MODE,blackHole.blackHoleTime,debug,settings,blackHole.massSolar,uv,game.time,star,blackHole.extension).ray;
    } else {
        ray = TraceSceneRay(camera.position.xyz,direction,blackHole.spin,blackHole.charge,game.quality,i32(blackHole.observerMode),frame,SPATIAL_GRID_MODE,blackHole.blackHoleTime,debug,settings,blackHole.massSolar,uv,game.time,star);
    }
    return PackDiagnostic(ray,debug,select(TraceMaxStep(blackHole.spin,blackHole.charge),TraceExtendedMaxStep(blackHole.spin,blackHole.charge),MaximalExtensionEnabled()),blackHole.backShiftMax);
}
