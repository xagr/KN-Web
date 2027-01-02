// Grid-off, half resolution only. Share the exact pixel centers, TAA jitter,
// material integration and output encoding with fs_grid_prepass.
@group(1) @binding(7) var preDir: texture_storage_2d<rgba32float, write>;
@group(1) @binding(8) var preRGB: texture_storage_2d<rgba16float, write>;
override MEDIA_GROUP_SIZE: u32;
