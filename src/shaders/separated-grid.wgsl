// Exterior specialization of NPGS BeginGridRadiusQueries / DrawGridEvent.
// Two shells, each crossed at most once per radial leg. Store all crossings,
// including those between lines. Four 20-byte hits + count = 84 bytes.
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

fn TraceSeparatedGrid(direction: vec3f, uv: vec2f) -> TraceResult {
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
    if (detail*8.0>f32(MAX_RADIAL_PANELS)) { return InvalidSeparatedRay(); }
    var r = min(ray.r,100.0);
    var distance = EntryDistance(ray.r,ray.v,o);
    var integral = vec3f(0,0,ray.time);
    if (ray.r > 100.0) { integral += FarSegment(ray.r,r,0.0,o,detail); }
    var arc = AngularArc(ray.n,ray.w,0.0);
    // Split the quadrature at the requested radii. Each event consumes its
    // Mino interval once. Retain the angular cursor through a radial turn.
    // Two shells on each leg plus one turn and the exit.
    for (var event=0; ; event++) {
        if (event>=6) { return InvalidSeparatedRay(); }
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
            if (all(arc.n==vec3f(0)) || !SeparatedFinite(vec4f(integral,0))) { return InvalidSeparatedRay(); }
            integral.x = 0.0;
            integral.z += o.a*o.a*arc.polar;
            let cs = cos(integral.y);
            let sn = sin(integral.y);
            let n = normalize(vec3f(cs*arc.n.x+sn*arc.n.z,arc.n.y,-sn*arc.n.x+cs*arc.n.z));
            let tag = select(0u,1u,next==outer) | select(16u,0u,inward);
            result.accumulated = DrawGridEvent(result.accumulated,n,next,integral.z,o.a,o.q2,result.energy,result.energy*o.L,tag,colored);
            if (result.accumulated.a > 0.99) { result.status = TRACE_OPAQUE; return result; }
        }
        if (next == o.root) { inward = false; }
        r = next;
        distance = nextDistance;
    }
    integral += FarSegment(100.0,TRACE_BOUNDARY,0.0,o,detail);
    result.direction = SeparatedSky(arc.n,arc.w,integral.xy,o,detail);
    if (!SeparatedFinite(vec4f(result.direction,result.energy)) || all(result.direction==vec3f(0))) {
        return InvalidSeparatedRay();
    }
    result.status = TRACE_ESCAPED;
    return result;
}
