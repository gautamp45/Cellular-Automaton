// Float32 tensors as the data contract stores them: little-endian, base64.
export interface Tensor {
  shape: number[];
  dtype: string;
  b64: string;
}

export function decodeTensor(t: Tensor): Float32Array {
  const binary = atob(t.b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
