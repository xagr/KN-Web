// Only grid-free disk and disk+jet prepasses use this module. Each lane
// owns one ray and its direct slots. A dispatch boundary makes
// its writes visible to the next kernel, including on partial tiles.
override RECORD_CHORDS: bool;
struct MediaBatchParams {
    tileBase: u32, columns: u32, stride: u32,
}
struct MediaRay {
    distortion: vec4f,
    phase: vec2f, thermal: vec2f,
    count: u32, energy: f32,
}
struct MediaChord {
    x0: vec4f, x1: vec4f,
    left: vec4f, right: vec4f,
    shape: vec4f,
    energy: f32, angle: f32, flags: u32, next: u32,
}
struct BatchRays {
    pages: atomic<u32>,
    data: array<MediaRay>,
}
@group(2) @binding(2) var<uniform> batch: MediaBatchParams;
@group(2) @binding(3) var<storage,read_write> rays: BatchRays;
@group(2) @binding(4) var<storage,read_write> chords: array<MediaChord>;
var<private> raySlot: u32;
var<private> chordCount: u32;
var<private> lastChord: u32;
// Use consecutive slots for neighboring rays. Only long lists need
// atomic allocation. Each extra page has a single writer/reader.
const DIRECT = 6u;
const PAGE = 2u;
const REPLAY = 0xffffffffu;

fn BatchPixel(group: vec3u, lane: u32) -> vec2u {
    let side = MEDIA_GROUP_SIZE;
    let id = group.x;
    let rows = (textureDimensions(preDir).y+side-1u)/side;
    let total = rows*batch.columns;
    let groups = min(batch.stride/(side*side),total-batch.tileBase);
    // Start upper batches from the central side. Long rays near the
    // hole can run while the GPU still has other tiles to schedule.
    let tile = batch.tileBase+select(id,groups-1u-id,batch.tileBase<total/2u);
    raySlot = group.x*side*side+lane;
    return vec2u(tile%batch.columns,tile/batch.columns)*side+vec2u(lane%side,lane/side);
}

fn ConsumeChord(base: vec4f, x0: vec4f, x1: vec4f, energy: f32, flags: u32) -> vec4f {
    if (!RECORD_CHORDS) { return IntegrateChord(base,x0,x1,energy,flags); }
    if (chordCount==REPLAY) { return base; }
    let slot = chordCount;
    chordCount++;
    if (slot<DIRECT) {
        lastChord = raySlot + slot*batch.stride;
    } else if ((slot-DIRECT)%PAGE==0u) {
        let first = DIRECT*batch.stride + PAGE*atomicAdd(&rays.pages,1u);
        if (first+PAGE>arrayLength(&chords)) {
            chordCount = REPLAY;
            stream.failed = true;
            return base;
        }
        chords[lastChord].next = first;
        lastChord = first;
    } else {
        lastChord++;
    }
    let shape = vec4f(materialCurve.relativeRadius,materialCurve.inverseStep,
                      materialCurve.axialExtent,materialCurve.planarExtent);
    let next = lastChord+select(1u,batch.stride,slot<DIRECT);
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
    if (chordCount==0u) {
        textureStore(preDir,pixel,pair.distortion);
        textureStore(preRGB,pixel,pair.volumetric);
    } else if (ray.status==TRACE_INVALID) {
        // An earlier opaque chord can hide an invalid later interval.
        chordCount = REPLAY;
    }
    rays.data[raySlot] = MediaRay(pair.distortion,stream.phase,stream.thermal,chordCount,ray.energy);
}

@compute @workgroup_size(MEDIA_GROUP_SIZE, MEDIA_GROUP_SIZE)
fn cs_shade(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixel = BatchPixel(group,lane);
    if (any(pixel >= textureDimensions(preDir))) { return; }
    // cs_record is the sole allocator. Reset for the next dispatch pair
    // after all writers finish. Tile lane zero is always in bounds.
    if (raySlot==0u) { atomicStore(&rays.pages,0u); }
    let ray = rays.data[raySlot];
    if (ray.count==0u || ray.count==REPLAY) { return; }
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
        color = IntegrateChord(color,chord.x0,chord.x1,chord.energy,chord.flags);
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
