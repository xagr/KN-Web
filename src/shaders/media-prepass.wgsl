// Grid-off, half resolution only. Share the exact pixel centers, TAA jitter,
// material integration and output encoding with fs_grid_prepass.
@group(1) @binding(7) var preDir: texture_storage_2d<rgba32float, write>;
@group(1) @binding(8) var preRGB: texture_storage_2d<rgba16float, write>;
override MEDIA_GROUP_SIZE: u32;

@compute @workgroup_size(MEDIA_GROUP_SIZE, MEDIA_GROUP_SIZE)
fn cs_trace(@builtin(global_invocation_id) gid: vec3u) {
    let pixel = gid.xy;
    if (any(pixel >= textureDimensions(preDir))) { return; }
    let pair = EncodeTrace(GridScreenRay(2u*pixel,2.0));
    textureStore(preDir,pixel,pair.distortion);
    textureStore(preRGB,pixel,pair.volumetric);
}

struct SparsePixels {
    count: atomic<u32>,
    coords: array<u32>,
}
@group(1) @binding(9) var<storage,read_write> indices: array<vec4u>;
@group(1) @binding(10) var<storage,read_write> hits: array<PrepassOutput>;
@group(3) @binding(1) var<storage,read> savedIndices: array<vec4u>;
@group(3) @binding(2) var<storage,read> savedHits: array<PrepassOutput>;
@group(1) @binding(11) var<storage,read_write> sparsePixels: SparsePixels;

var<workgroup> retraceMask: array<atomic<u32>,2>;
var<workgroup> sparseBase: u32;

fn TileId(pixel: vec2u) -> u32 {
    let stride = (u32(game.resolution.x)+7u)/8u;
    return (pixel.y/8u)*stride+pixel.x/8u;
}

// Each 8x8 tile records its starting index and two 32-bit lane masks.
// Popcount gives a stable, row-major offset for the exact same ray in both stages.
fn TileOffset(mask: vec2u, lane: u32) -> u32 {
    let below = (1u << (lane & 31u))-1u;
    return select(countOneBits(mask.x & below),
                  countOneBits(mask.x)+countOneBits(mask.y & below),lane >= 32u);
}

@compute @workgroup_size(8,8)
fn cs_collect(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixel = gid.xy;
    var repair = false;
    if (all(pixel < vec2u(game.resolution))) {
        var data: PrepassOutput;
        repair = blackHole.fullTrace > 0.5 || !GridSample(pixel,&data);
        if (repair) { atomicOr(&retraceMask[lane/32u],1u << (lane & 31u)); }
    }
    workgroupBarrier();
    let mask = vec2u(atomicLoad(&retraceMask[0]),atomicLoad(&retraceMask[1]));
    if (lane == 0u) {
        let n = countOneBits(mask.x)+countOneBits(mask.y);
        if (n > 0u) {
            sparseBase = atomicAdd(&sparsePixels.count,n);
            indices[TileId(pixel)] = vec4u(mask,sparseBase,0u);
        } else {
            indices[TileId(pixel)] = vec4u(0u);
        }
    }
    workgroupBarrier();
    if (repair) {
        let index = sparseBase+TileOffset(mask,lane);
        if (index < arrayLength(&hits)) {
            sparsePixels.coords[index] = pixel.x | (pixel.y<<16u);
        }
    }
}

@compute @workgroup_size(64)
fn cs_refine(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= min(arrayLength(&hits),atomicLoad(&sparsePixels.count))) { return; }
    let coord = sparsePixels.coords[gid.x];
    let pixel = vec2u(coord & 65535u,coord >> 16u);
    hits[gid.x] = EncodeTrace(GridScreenRay(pixel,1.0));
}

@fragment
fn fs_sparse_resolve(input: VertexOutput) -> @location(0) vec4f {
    let uv = input.position.xy/game.resolution;
    let pixel = vec2u(input.position.xy);
    var data: PrepassOutput;
    if (blackHole.fullTrace > 0.5 || !GridSample(pixel,&data)) {
        let tile = savedIndices[TileId(pixel)];
        let lane = (pixel.y%8u)*8u+(pixel.x%8u);
        let index = tile.z+TileOffset(tile.xy,lane);
        if (index < arrayLength(&savedHits) && (tile[lane/32u] & (1u << (lane & 31u))) != 0u) {
            data = savedHits[index];
        } else {
            // Overflow executes the original full-precision ray.
            data = EncodeTrace(GridScreenRay(pixel,1.0));
        }
    }
    let shift = length(data.distortion.xyz);
    return CompositeLens(input.uv,uv,data,data.distortion.xyz/(shift+1e-9),shift);
}
