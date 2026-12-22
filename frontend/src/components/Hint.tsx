import React, { useEffect, useId, useRef, useState } from 'react'
import { chartHelp, type ChartId } from '../lib/chartHelp'
import { fieldHelp, type FieldId } from '../lib/fieldHelp'

function HelpPopover({ label, wide, children }: { label: string; wide?: boolean; children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  const tip = useId()
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent ? event.key === 'Escape' : !ref.current?.contains(event.target as Node)) setOpen(false)
    }
    window.addEventListener('pointerdown', close)
    window.addEventListener('keydown', close)
    return () => { window.removeEventListener('pointerdown', close); window.removeEventListener('keydown', close) }
  }, [open])
  // preventDefault stops a surrounding <label> from forwarding the click to its input.
  return <span className="hint" ref={ref}><button type="button" className="hint-button" aria-label={`Help: ${label}`} aria-expanded={open} aria-describedby={open ? tip : undefined} onClick={event => { event.preventDefault(); setOpen(value => !value) }}>?</button>{open && <span role="tooltip" id={tip} className={`hint-popover ${wide ? 'wide' : ''}`} onClick={event => event.preventDefault()}>{children}</span>}</span>
}

export function Hint({ id }: { id: FieldId }) {
  const help = fieldHelp[id]
  return <HelpPopover label={help.label}><b>{help.label}</b> {help.short} <em>Typical: {help.typical}</em></HelpPopover>
}

export function ChartHint({ id }: { id: ChartId }) {
  const help = chartHelp[id]
  return <HelpPopover label={help.label} wide><b>{help.label}</b><span><strong>What it shows:</strong> {help.shows}</span><span><strong>How to read it:</strong> {help.read}</span><em>Keep in mind: {help.caution}</em></HelpPopover>
}
