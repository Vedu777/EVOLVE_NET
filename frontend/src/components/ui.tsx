import React from 'react'
import { useLocation } from 'react-router-dom'
import { Activity,Database,ScanLine,Boxes,FlaskConical,ChartScatter,BrainCircuit,ShieldCheck,Scale,GitCompare } from 'lucide-react'

export function PageTitle({ eyebrow, title, description, action }: { eyebrow: string; title: string; description?: string; action?: React.ReactNode }) {
  const path=useLocation().pathname
  const Icon=({'/datasets':Database,'/zoo':Boxes,'/intelligence':BrainCircuit,'/pareto':ChartScatter,'/analytics':FlaskConical,'/evidence':Scale,'/robustness':ShieldCheck,'/inference':ScanLine,'/compare':GitCompare} as Record<string,typeof Activity>)[path]||Activity
  return <div className="page-title pulseTitle"><div><div className="eyebrow"><Icon size={16}/> {eyebrow}</div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action && <div className="titleActions">{action}</div>}</div>
}

export function SummaryRow({ label, value }: { label: string; value: string }) {
  return <div className="summary-row"><span>{label}</span><b>{value}</b></div>
}
