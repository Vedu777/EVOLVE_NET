import React from 'react'
import { useLocation } from 'react-router-dom'

export function PageTitle({ eyebrow, title, description, action }: { eyebrow: string; title: string; description?: string; action?: React.ReactNode }) {
  const isBuilder = useLocation().pathname === '/new'
  return <div className={`page-title ${isBuilder ? 'builder-title' : ''}`}><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1>{description && <p>{description}</p>}{isBuilder && <div className="builder-steps"><span><b>01</b> Task and dataset</span><i /><span><b>02</b> Search strategy</span><i /><span><b>03</b> Compute</span></div>}</div>{action && <div>{action}</div>}</div>
}

export function SummaryRow({ label, value }: { label: string; value: string }) {
  return <div className="summary-row"><span>{label}</span><b>{value}</b></div>
}
