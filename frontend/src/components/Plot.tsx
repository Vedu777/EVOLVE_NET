import React, { memo, useState } from 'react'
import { ResponsiveContainer } from 'recharts'

type Props={width:string;height:number;children:React.ReactElement<any>}
const fields=(chart:Props['children'])=>React.Children.toArray(chart.props.children).filter(React.isValidElement) as React.ReactElement<any>[]
function signature({children,height}:Props){
 return JSON.stringify([height,children.props.data,fields(children).map(x=>x.props)],(key,value)=>key==='children'?undefined:value)
}
export const Plot=memo(function Plot({children,height}:Props){
 const [pinned,setPinned]=useState('')
 const series=fields(children).filter(c=>c.props.data||c.props.type==='monotone')
 const rows=children.props.data||series[0]?.props.data||[]
 function inspect(target:HTMLElement){
 const tip=target.closest('.plot')?.querySelector<HTMLElement>('.recharts-tooltip-wrapper')
 if(tip&&getComputedStyle(tip).visibility==='visible')setPinned(tip.innerText)
 }
 return <div className="plot">
 <div className="keys">{series.map((s,i)=><span key={i}><i style={{background:s.props.stroke||s.props.fill}}/>{s.props.name||'Measured results'}</span>)}</div>
 <div onClick={e=>inspect(e.currentTarget)}><ResponsiveContainer width="100%" height={height}>{children}</ResponsiveContainer></div>
 {pinned&&<button className="pinned" onClick={()=>setPinned('')}>{pinned} ×</button>}
 <details><summary>Inspect data · {rows.length} points</summary>{rows.map((r:any,i:number)=><p key={i}>{Object.entries(r).filter(([,v])=>typeof v==='number'||typeof v==='string').map(([k,v])=>k.replaceAll('_',' ')+' '+v).join(' · ')}</p>)}</details>
 </div>
},(a,b)=>signature(a)===signature(b))

