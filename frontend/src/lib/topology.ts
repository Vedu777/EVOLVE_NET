export type Genome = { layers?: { type: string; [key: string]: any }[]; num_classes?: number }

const tints: Record<string,string> = {
  conv:'#369aff', residual:'#48e4e6', depthwise_separable:'#5084d2',
  pool:'#f9ae60', max_pool:'#f9ae60', avg_pool:'#f9ae60', global_avg_pool:'#f9ae60',
  linear:'#c6dafe', classifier:'#c6dafe'
}

/** One plane per recorded layer. Scale is logarithmic and bounded for readability. */
export function planes(genome?: Genome) {
  return (genome?.layers || []).map(({type,out_channels,out_features},index)=>{
    const width=Number(out_channels ?? out_features)
    const size=Number.isFinite(width)&&width>0
      ? Math.min(1.18,.48+.085*Math.log2(width)) : type.includes('pool') ? .62 : .74
    return {index,type,size,color:tints[type] || '#789abf'}
  })
}

type Scored = { experiment_id: string; genome: any; metrics?: Record<string, any> }
/** The measured best design of each run, indexed by run. */
export function bestDesigns<T extends Scored>(items: T[]): Map<string, T> {
  const best = new Map<string, T>()
  for (const item of items) {
    const score = item.metrics?.validation_accuracy
    if (!item.genome?.layers?.length || !Number.isFinite(score)) continue
    if (score > (best.get(item.experiment_id)?.metrics?.validation_accuracy ?? -1)) best.set(item.experiment_id, item)
  }
  return best
}

const conv = (out_channels: number, kernel_size = 3) => ({ type: 'conv', out_channels, kernel_size })
const res = (out_channels: number) => ({ type: 'residual', out_channels, kernel_size: 3 })
const deep = (out_channels: number) => ({ type: 'depthwise_separable', out_channels, kernel_size: 5 })
const pool = { type: 'max_pool', kernel_size: 2 }, end = { type: 'classifier', out_features: 5 }
/** Decorative examples for places with no results yet. */
export const exampleGenomes: Genome[] = [
  { layers: [res(16), pool, res(64), conv(32), conv(16), end] },
  { layers: [conv(64), deep(32), conv(16), { type: 'linear', out_features: 64 }, end] },
  { layers: [res(128), res(32), pool, conv(16), end] },
  { layers: [deep(64), pool, conv(32), res(16), end] },
]
