// Only grid-free disk and disk+jet prepasses use this module. Each lane
// owns one ray and its direct slots. A dispatch boundary makes
// its writes visible to the next kernel, including on partial tiles.
override RECORD_CHORDS: bool;
struct MediaBatchParams {
    tileBase: u32, columns: u32, stride: u32, step: u32,
}
struct MediaRay {
    distortion: vec4f,
    phase: vec2f, thermal: vec2f,
    // The receiver fills the last 4 bytes of the existing 48-byte slot.
    count: u32, energy: f32, jetEnd: u32, receiver: f32,
}
struct MediaChord {
    x0: vec4f, x1: vec4f,
    left: vec4f, right: vec4f,
    shape: vec4f,
    energy: f32, angle: f32, flags: u32, next: u32,
}
struct BatchRays {
    extra: atomic<u32>,
    data: array<MediaRay>,
}
@group(2) @binding(2) var<uniform> batch: MediaBatchParams;
@group(2) @binding(3) var<storage,read_write> rays: BatchRays;
@group(2) @binding(4) var<storage,read_write> chords: array<MediaChord>;
var<private> raySlot: u32;
var<private> chordCount: u32;
var<private> lastChord: u32;

// Exclusive ends of the two ordered lists. Empty interior chords can
// still change the phase at a later hit and must be sampled as before.
var<private> diskEnd: u32;
var<private> jetEnd: u32;

// The disk tests the interpolated chord height before bending the sample.
// Leave a margin for mix() rounding at a grazing endpoint.
fn MayShadeDisk(a: vec3f, b: vec3f) -> bool {
    let g = emission.geometry;
    let roof = DiskSampleRoof(g.x,g.y,g.z,g.w,blackHole.spin*CONST_M);
    let limit = roof+0.00001*(1.0+max(abs(a.y),abs(b.y)));
    return !(min(a.y,b.y)>limit || max(a.y,b.y)<-limit);
}

// A fixed projection gives a lower bound on cylindrical radius. If both
// endpoints project beyond the outer cone, convexity of |y| excludes the
// whole chord. Enlarge the cone for the rational curve and f32 roundoff.
// A zero axis or an inconclusive projection always retains the chord.
fn MayShadeJet(a: vec3f, b: vec3f) -> bool {
    let axis = a.xz+b.xz;
    let radius = JetOuterRadius(emission.geometry.x,materialCurve.axialExtent)
               + materialCurve.planarExtent;
    let scale = max(abs(a),abs(b));
    let pad = 0.0001*(1.0+radius+max(scale.x,scale.z)+scale.y);
    let outer = radius+pad+0.25*abs(vec2f(a.y,b.y));
    let projected = vec2f(dot(a.xz,axis),dot(b.xz,axis));
    return !all(projected>outer*length(axis));
}

const DIRECT = 4u;
const REPLAY = 0xffffffffu;

fn BatchPixel(group: vec3u, lane: u32) -> vec2u {
    let side = MEDIA_GROUP_SIZE;
    let id = group.x;
    // A batch visits one residue class of the linear tile index. Walk
    // outwards from its middle to schedule the longest rays early.
    let rows = (textureDimensions(preDir).y+side-1u)/side;
    let total = rows*batch.columns;
    let groups = (total-batch.tileBase+batch.step-1u)/batch.step;
    let offset = select(groups/2u+id/2u,groups/2u-1u-id/2u,id%2u==1u);
    let tile = batch.tileBase+batch.step*offset;
    raySlot = group.x*side*side+lane;
    return vec2u(tile%batch.columns,tile/batch.columns)*side+vec2u(lane%side,lane/side);
}

fn ConsumeChord(base: vec4f, x0: vec4f, x1: vec4f, energy: f32, flags: u32) -> vec4f {
    if (!RECORD_CHORDS) { return IntegrateChord(base,x0,x1,energy,flags); }
    if (chordCount==REPLAY) { return base; }
    let slot = chordCount;
    chordCount++;
    if ((flags&1u)!=0u && MayShadeDisk(x0.xyz,x1.xyz)) { diskEnd = chordCount; }
    if ((flags&2u)!=0u && MayShadeJet(x0.xyz,x1.xyz)) { jetEnd = chordCount; }
    // Neighboring rays share a plane for each direct slot. Beyond it,
    // link only the extra slots actually used by this ray.
    if (slot<DIRECT) {
        lastChord = raySlot + slot*batch.stride;
    } else {
        let first = DIRECT*batch.stride + atomicAdd(&rays.extra,1u);
        if (first>=arrayLength(&chords)) {
            chordCount = REPLAY;
            stream.failed = true;
            return base;
        }
        chords[lastChord].next = first;
        lastChord = first;
    }
    let shape = vec4f(materialCurve.relativeRadius,materialCurve.inverseStep,
                      materialCurve.axialExtent,materialCurve.planarExtent);
    // The last link is never dereferenced. A shared successor replaces
    // the default plane stride before the next dispatch.
    let next = lastChord+batch.stride;
    chords[lastChord] = MediaChord(x0,x1,materialCurve.left,materialCurve.right,
                                   shape,energy,stream.angle,flags,next);
    return base;
}

@compute @workgroup_size(MEDIA_GROUP_SIZE, MEDIA_GROUP_SIZE)
fn cs_record(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixel = BatchPixel(group,lane);
    if (any(pixel >= textureDimensions(preDir))) { return; }
    let ray = GridScreenRay(2u*pixel,2.0);
    let pair = EncodeTrace(ray);
    if (chordCount!=REPLAY && ray.status!=TRACE_INVALID) {
        chordCount = max(diskEnd,jetEnd);
    }
    if (chordCount==0u) {
        textureStore(preDir,pixel,pair.distortion);
        textureStore(preRGB,pixel,pair.volumetric);
    } else if (ray.status==TRACE_INVALID) {
        // An earlier opaque chord can hide an invalid later interval.
        chordCount = REPLAY;
    }
    rays.data[raySlot] = MediaRay(pair.distortion,stream.phase,stream.thermal,chordCount,ray.energy,jetEnd,ReceiverEnergy);
}

@compute @workgroup_size(MEDIA_GROUP_SIZE, MEDIA_GROUP_SIZE)
fn cs_shade(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixel = BatchPixel(group,lane);
    if (any(pixel >= textureDimensions(preDir))) { return; }
    // cs_record is the sole allocator. Reset for the next dispatch pair
    // after all writers finish. Tile lane zero is always in bounds.
    if (raySlot==0u) { atomicStore(&rays.extra,0u); }
    let ray = rays.data[raySlot];
    if (ray.count==0u || ray.count==REPLAY) { return; }
    ReceiverEnergy = ray.receiver;
    stream.phase = ray.phase;
    stream.thermal = ray.thermal;
    var color = vec4f(0,0,0,1);
    var distortion = ray.distortion;
    var index = raySlot;
    for (var i=0u; i<ray.count; i++) {
        let chord = chords[index];
        index = chord.next;
        let shape = chord.shape;
        // Dense surfaces always use the inline path.
        materialCurve = MaterialCurve(chord.left,chord.right,shape.x,shape.y,
                                      shape.z,shape.w,SeparatedBoundary(),false);
        stream.angle = chord.angle;
        let flags = select(chord.flags & ~2u,chord.flags,i<ray.jetEnd);
        color = IntegrateChord(color,chord.x0,chord.x1,chord.energy,flags);
        if (!SeparatedFinite(color)) {
            rays.data[raySlot].count = REPLAY;
            return;
        }
        if (MaterialOpaque(color)) {
            let opaque = TraceResult(vec3f(0),TRACE_OPAQUE,0u,0.0,color,ray.energy);
            distortion = EncodeTrace(opaque).distortion;
            break;
        }
    }
    textureStore(preDir,pixel,distortion);
    textureStore(preRGB,pixel,color);
}

@compute @workgroup_size(MEDIA_GROUP_SIZE, MEDIA_GROUP_SIZE)
fn cs_retrace(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixel = BatchPixel(group,lane);
    if (any(pixel >= textureDimensions(preDir))) { return; }
    if (rays.data[raySlot].count!=REPLAY) { return; }
    let pair = EncodeTrace(GridScreenRay(2u*pixel,2.0));
    textureStore(preDir,pixel,pair.distortion);
    textureStore(preRGB,pixel,pair.volumetric);
}
