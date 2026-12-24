import React, { useContext, useMemo } from 'react'
import { useLocation } from 'react-router-dom'
import { exampleGenomes } from '../lib/topology'
import { LayerStack, Designs } from './LayerStack'
import { stageOf } from './Navigation'

/** Three different-looking recorded designs, or examples before the first result. */
export function useExamples() {
  const designs = useContext(Designs)
  return useMemo(() => {
    const seen = new Map<string, any>()
    for (const design of designs.values()) seen.set(JSON.stringify(design.genome.layers), design.genome)
    return [...[...seen.values()].slice(0, 3), ...exampleGenomes].slice(0, 3)
  }, [designs])
}

export function PageTitle({ title, description, action }: { eyebrow?: string; title: string; description?: string; action?: React.ReactNode }) {
  const stage = stageOf(useLocation().pathname), examples = useExamples()
  return <header className={`banner stage-${stage.id}`}>
    <div className="bannerArt" aria-hidden="true">{examples.map((genome, i) => <LayerStack key={i} genome={genome} size="100%"/>)}</div>
    <div className="bannerText"><h1>{title}</h1>{description && <p>{description}</p>}{action && <div className="titleActions">{action}</div>}</div></header>
}

export function SummaryRow({ label, value }: { label: string; value: string }) {
  return <div className="summary-row"><span>{label}</span><b>{value}</b></div>
}
