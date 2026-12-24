/** Turns a recorded architecture into a flower. Same layers, same flower: nothing here is random. */
export type Petal = 'round' | 'notch' | 'narrow' | 'point' | 'sepal'
export type Ring = { layer: number; petal: Petal; count: number; color: string; reach: number; width: number; turn: number; dots: number }
export type Recipe = { rings: Ring[]; classes: number }
export type Genome = { layers?: { type: string; [key: string]: any }[]; num_classes?: number }

const families: Record<string, [Petal, string[]]> = {
  conv: ['round', ['#ffc62b', '#ff9023', '#ff4f2b', '#d61f4c']],
  residual: ['notch', ['#ffa6d6', '#ff6fb7', '#cf4fd8', '#7d4bf0']],
  depthwise_separable: ['narrow', ['#a8dcff', '#62b8ff', '#3f8bff', '#2b58e0']],
}
const pools = ['pool', 'max_pool', 'avg_pool']
const clamp = (n: number, low: number, high: number) => Math.min(high, Math.max(low, n))
/** 16, 32, 64, 128+ channels pick the first to last shade. */
const shade = (channels: number) => clamp(Math.round(Math.log2(Math.max(1, channels))) - 4, 0, 3)

export function bloom(genome: Genome | undefined): Recipe {
  const rings: Ring[] = []
  let classes = genome?.num_classes ?? 0
  ;(genome?.layers ?? []).forEach((layer, index) => {
    const add = (petal: Petal, count: number, color: string, width: number) => rings.push({ layer: index, petal, count, color, width, reach: 0, turn: 0, dots: 0 })
    const family = families[layer.type]
    if (family) {
      const channels = Number(layer.out_channels) || 16
      add(family[0], clamp(Math.round(Math.sqrt(channels) * 1.45), 5, 18), family[1][shade(channels)], .82 + (Number(layer.kernel_size) || 3) * .05)
    } else if (pools.includes(layer.type)) add('sepal', 10, '#2fae74', .6)
    else if (layer.type === 'linear') add('point', clamp(Math.round(Math.sqrt(Number(layer.out_features) || 16) * 1.3), 6, 16), '#fff3d1', .8)
    else if (layer.type === 'classifier') classes = Number(layer.out_features) || classes
    else if (rings.length && layer.type !== 'flatten' && layer.type !== 'global_avg_pool') rings[rings.length - 1].dots++
  })
  const step = Math.min(21, 66 / Math.max(1, rings.length))
  rings.forEach((ring, i) => { ring.reach = 96 - i * step; ring.turn = i % 2 ? 180 / ring.count : 0 })
  return { rings, classes }
}

/** One petal pointing up from the centre (flower radius 100): the whole outline, and its shaded right half. */
export function petalPaths(ring: Ring): [string, string] {
  const r = ring.reach, w = Math.min(r * .46, (Math.PI * r / ring.count) * ring.width)
  // Each half is a list of [x, y] control points running from the centre to the tip.
  const half: Record<Petal, [number, number][]> = {
    round: [[.4, .3], [1.35, .55], [1, .84], [.85, .96], [.4, 1], [0, 1]],
    notch: [[.5, .3], [1.25, .62], [.85, .92], [.65, 1], [.3, 1.02], [0, .87]],
    narrow: [[.4, .25], [.7, .45], [.66, .65], [.6, .85], [.25, .97], [0, 1]],
    point: [[.6, .2], [1.05, .4], [.95, .6], [.8, .75], [.3, .88], [0, 1]],
    sepal: [[.15, .2], [.3, .4], [.36, .6], [.5, .8], [.25, .95], [0, 1]],
  }
  const points = half[ring.petal], xy = (side: number, [x, y]: [number, number]) => `${(side * x * w).toFixed(1)} ${(-y * r).toFixed(1)}`
  const [a, b, c, d, f, tip] = points
  const right = `${xy(1, f)} ${xy(1, d)} ${xy(1, c)}C${xy(1, b)} ${xy(1, a)} 0 0Z`
  return [`M0 0C${xy(-1, a)} ${xy(-1, b)} ${xy(-1, c)}C${xy(-1, d)} ${xy(-1, f)} ${xy(1, tip)}C${right}`, `M0 0L${xy(1, tip)}C${right}`]
}

type Scored = { experiment_id: string; genome: any; metrics?: Record<string, any> }
/** The measured best design of each run, so a run can wear its own flower. */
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
