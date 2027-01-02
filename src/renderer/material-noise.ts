// BlackHoleNoise.h interleaves two 16-bit channels. KN-Web's disk and
// legacy jet only sample the first. Filter both bytes in one rg8unorm
// fetch, preserving the lattice without optional 16-bit normalized formats.
const size = 128;

export function noiseLattice() {
  const data = new Uint8Array(size**3*2);
  for (let i=0; i<data.length; i+=2) {
    let hash = i+0x9e3779b9;
    hash = Math.imul(hash ^ (hash >>> 16),0x7feb352d);
    hash = Math.imul(hash ^ (hash >>> 15),0x846ca68b);
    hash ^= hash >>> 16;
    data[i] = hash >>> 24;
    data[i+1] = hash >>> 16;
  }
  return data;
}

export function createMaterialNoise(device: GPUDevice) {
  const texture = device.createTexture({
    label:'Single-hole noise', dimension:'3d', size:[size,size,size], format:'rg8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({texture},noiseLattice(),{bytesPerRow:size*2,rowsPerImage:size},[size,size,size]);
  const sampler = device.createSampler({
    addressModeU:'repeat', addressModeV:'repeat', addressModeW:'repeat',
    minFilter:'linear', magFilter:'linear',
  });
  return { texture, view:texture.createView(), sampler };
}
