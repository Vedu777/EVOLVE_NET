type Layer = { type: string; [key: string]: any }
export type LayerInfo = { label: string; shape: string; detail: string }

const times = (k: number) => `${k}×${k}`

export function layerLabel(layer: Layer, classCount?: number): string {
  switch (layer.type) {
    case 'conv': return `Conv ${times(layer.kernel_size)} · ${layer.out_channels} ch`
    case 'residual': return `Residual ${times(layer.kernel_size ?? 3)} · ${layer.out_channels} ch`
    case 'depthwise_separable': return `Depthwise separable ${times(layer.kernel_size ?? 3)} · ${layer.out_channels} ch`
    case 'max_pool': return `Max pool ${times(layer.kernel_size ?? 2)}`
    case 'avg_pool': return `Avg pool ${times(layer.kernel_size ?? 2)}`
    case 'pool': return `${layer.pool_type === 'avg' ? 'Avg' : 'Max'} pool ${times(layer.kernel_size ?? 2)}`
    case 'global_avg_pool': return 'Global avg pool'
    case 'batch_norm': return 'Batch norm'
    case 'flatten': return 'Flatten'
    case 'linear': return `Dense ${layer.out_features}`
    case 'classifier': return `Classifier → ${layer.out_features ?? classCount} classes`
    case 'dropout': return `Dropout ${layer.rate}`
    case 'relu': return 'ReLU'
    case 'leaky_relu': return 'Leaky ReLU'
    case 'gelu': return 'GELU'
    default: return String(layer.type).replaceAll('_', ' ')
  }
}

/** Output shape after each layer. Mirrors the shape rules in backend/app/nas/genome.py. */
export function describeGenome(genome: { input_shape?: number[]; num_classes?: number; layers?: Layer[] }): LayerInfo[] {
  let [channels, height, width] = genome.input_shape ?? [0, 0, 0]
  const known = !!genome.input_shape
  let flat = false
  const output = (k: number, stride: number, padding: number) => {
    height = Math.floor((height + 2 * padding - k) / stride) + 1
    width = Math.floor((width + 2 * padding - k) / stride) + 1
  }
  return (genome.layers ?? []).map(layer => {
    if (layer.type === 'conv') { output(layer.kernel_size, layer.stride ?? 1, layer.padding ?? 0); channels = layer.out_channels }
    else if (layer.type === 'residual' || layer.type === 'depthwise_separable') { const k = layer.kernel_size ?? 3; output(k, layer.stride ?? 1, Math.floor(k / 2)); channels = layer.out_channels }
    else if (['max_pool', 'avg_pool', 'pool'].includes(layer.type)) { const k = layer.kernel_size ?? 2; output(k, layer.stride ?? k, layer.padding ?? 0) }
    else if (layer.type === 'global_avg_pool') { height = 1; width = 1 }
    else if (layer.type === 'flatten') { flat = true; channels = channels * height * width }
    else if (layer.type === 'linear' || layer.type === 'classifier') channels = layer.out_features
    const shape = !known ? '' : flat ? `${channels}` : `${channels} × ${height} × ${width}`
    const detail = Object.entries(layer).filter(([key]) => key !== 'type').map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value}`).join(', ')
    return { label: layerLabel(layer, genome.num_classes), shape, detail }
  })
}
