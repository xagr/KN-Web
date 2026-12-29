fn TraceScreen(uv: vec2<f32>) -> TraceResult {
    var direction = ScreenDirection(uv);
    if (blackHole.observerMode == -1.0) {
        direction = FragUvToDir(uv,tan(game.fovRadians*0.5),game.resolution);
    }
    let frame = ObserverTetrad(camera.observerU,camera.observerE1,camera.observerE2,camera.observerE3,camera.velocity.w > 0.5);
    var debug = 0;
    if (DIAGNOSTICS_ENABLED) { debug = select(i32(DiagnosticMode()),3,game.debugView == 4u); }
    let settings = RadiationSettings(emission.geometry,emission.material,emission.color,emission.effects,emission.jet,emission.control);
    let star = DenseStarSettings(emission.starSurface,emission.starControl);
    var ray: TraceResult;
    if (MaximalExtensionEnabled()) {
        ray = TraceExtendedSceneRay(camera.position.xyz,direction,blackHole.spin,blackHole.charge,game.quality,i32(blackHole.observerMode),camera.velocity.xyz,frame,SPATIAL_GRID_MODE,blackHole.blackHoleTime,debug,settings,blackHole.massSolar,uv,game.time,star,blackHole.extension).ray;
    } else {
        ray = TraceSceneRay(camera.position.xyz,direction,blackHole.spin,blackHole.charge,game.quality,i32(blackHole.observerMode),camera.velocity.xyz,frame,SPATIAL_GRID_MODE,blackHole.blackHoleTime,debug,settings,blackHole.massSolar,uv,game.time,star);
    }
    return PackDiagnostic(ray,debug,select(TraceMaxStep(blackHole.spin,blackHole.charge),TraceExtendedMaxStep(blackHole.spin,blackHole.charge),MaximalExtensionEnabled()),blackHole.backShiftMax);
}
