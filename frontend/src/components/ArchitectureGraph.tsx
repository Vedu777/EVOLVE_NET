import { describeGenome } from '../lib/genomeLabels'

export function ArchitectureGraph({ genome }: { genome: any }) {
  const layers = describeGenome(genome)
  return <div className="architecture-graph scrollable">{layers.map((layer, index) => <div key={index} className="graph-layer"><div className="graph-node" title={layer.detail || layer.label}><small>{String(index + 1).padStart(2, '0')}</small><b>{layer.label}</b><span>{layer.shape || 'layer'}</span></div>{index < layers.length - 1 && <div className="graph-link" />}</div>)}</div>
}
