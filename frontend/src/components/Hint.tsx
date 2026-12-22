import { useEffect, useId, useRef, useState } from 'react'
import { fieldHelp, type FieldId } from '../lib/fieldHelp'

export function Hint({ id }: { id: FieldId }) {
  const help = fieldHelp[id]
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
  // preventDefault stops the surrounding <label> from forwarding the click to its input.
  return <span className="hint" ref={ref}><button type="button" className="hint-button" aria-label={`Help: ${help.label}`} aria-expanded={open} aria-describedby={open ? tip : undefined} onClick={event => { event.preventDefault(); setOpen(value => !value) }}>?</button>{open && <span role="tooltip" id={tip} className="hint-popover" onClick={event => event.preventDefault()}><b>{help.label}</b> {help.short} <em>Typical: {help.typical}</em></span>}</span>
}
