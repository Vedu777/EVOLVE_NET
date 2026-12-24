import { useState } from 'react'
import { describeGenome } from '../lib/genomeLabels'
import { ChartHint } from './Hint'
import { bloom } from '../lib/bloom'
import { Bloom } from './Bloom'
const descriptions:Record<string,string>={
 conv:'Scans small image regions for patterns like edges and textures.',
 residual:'Learns new features while keeping a shortcut for earlier information.',
 depthwise_separable:'Filters channels individually, then mixes them to reduce computation.',
 pool:'Condenses nearby values to shrink the feature map.',
 max_pool:'Keeps the strongest response in each small region.',
 avg_pool:'Averages each small region to summarize nearby features.',
 global_avg_pool:'Compresses each feature map into one average value.',
 batch_norm:'Rescales features to stabilize training.',
 flatten:'Arranges all features into a single list.',
 linear:'Combines input features into learned scores.',
 classifier:'Produces one score for each possible class.',
 dropout:'Randomly switches off some inputs during training to reduce memorization.',
 relu:'Keeps positive signals and removes negative ones.',
 leaky_relu:'Keeps a small part of negative signals.',
 gelu:'Smoothly adjusts how strongly each signal passes through.'
}
const tint=(genome:any,layer:number)=>bloom(genome).rings.find(ring=>ring.layer===layer)?.color
export function ArchitectureGraph({genome}:{genome:any}){
 const layers=describeGenome(genome)
 const [selected,setSelected]=useState(0)
 const i=layers[selected]?selected:0
 if(!layers.length)return <p>Layer details were not recorded.</p>
 return <div className="anatomy"><div className="anatomyFlower"><Bloom genome={genome} size="100%" lit={i} label="Flower drawn from this architecture"/></div>
 <div><div className="gridLabel">Data flow <ChartHint id="architecture"/></div>
 <ol className="flow">{layers.map((layer,j)=><li key={j}><button type="button" title={layer.detail} aria-pressed={i===j} onClick={()=>setSelected(j)}>
 <i style={{background:tint(genome,j)}}/><b>{layer.label}</b><small>{layer.shape}</small></button></li>)}</ol>
 <div className="layerNote" aria-live="polite" key={i}><b>{layers[i].label}</b><p>{descriptions[genome.layers[i].type]||layers[i].detail}</p></div></div></div>
}
