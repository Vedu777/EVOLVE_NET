import { motion, useReducedMotion } from 'motion/react'
import { Link, useLocation } from 'react-router-dom'
import { ChartScatter, FolderOpen, House, Search, WandSparkles, type LucideIcon } from 'lucide-react'
import type { Genome } from '../lib/topology'
import { LayerStack } from './LayerStack'

type Page = [label: string, path: string]
type Stage = { id: string; label: string; Icon: LucideIcon; pages: Page[] }
export const stages: Stage[] = [
  { id: 'home', label: 'Home', Icon: House, pages: [['Overview', '/']] },
  { id: 'data', label: 'Prepare images', Icon: FolderOpen, pages: [['Prepare images', '/datasets']] },
  { id: 'search', label: 'Run a search', Icon: Search, pages: [['Experiments', '/experiments'], ['New experiment', '/new'], ['Compare runs', '/compare']] },
  { id: 'results', label: 'Understand results', Icon: ChartScatter, pages: [['Architecture Zoo', '/zoo'], ['Pareto explorer', '/pareto'], ['Research analytics', '/analytics'], ['Strategy evidence', '/evidence'], ['Search intelligence', '/intelligence'], ['Robustness lab', '/robustness']] },
  { id: 'use', label: 'Use a model', Icon: WandSparkles, pages: [['Model inference', '/inference']] },
]
export const allPages: Page[] = stages.flatMap(stage => stage.pages)
export function stageOf(path: string) {
  const known = path.startsWith('/experiments') || path.startsWith('/groups') ? '/experiments' : path
  return stages.find(stage => stage.pages.some(page => page[1] === known)) ?? stages[0]
}
const isHere = (path: string, page: string) => path === page || (page === '/experiments' && /^\/(experiments|groups)\//.test(path))

/** Expand the pages in the current stage. */
export function Navigation({ genome }: { genome?: Genome }) {
  const path = useLocation().pathname, open = stageOf(path), reduced = useReducedMotion()
  return <nav className="mainNav" aria-label="Main">
    <Link to="/" className="navHead"><LayerStack genome={genome} size={48}/><b>EVOLVE-NET</b></Link>
    <ul className="stem">{stages.map(stage => {
      const active = stage === open, many = stage.pages.length > 1
      return <li key={stage.id} className={active ? 'stage open' : 'stage'}>
        <Link to={stage.pages[0][1]} aria-current={active && !many ? 'page' : undefined}>
          {active && <motion.span layoutId={reduced ? undefined : 'bud'} className="bud" transition={{ type: 'spring', stiffness: 260, damping: 31 }}/>}
          <span className="node"><stage.Icon size={18}/></span><span>{stage.label}</span></Link>
        {active && many && <motion.ul className="shoots" initial={reduced ? false : { height: 0 }} animate={{ height: 'auto' }} transition={{ duration: .42, ease: [.2, .8, .2, 1] }}>{stage.pages.map(([label, to], i) => <motion.li key={to} initial={reduced ? false : { opacity: 0, x: -14 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: .08 + i * .05, type: 'spring', stiffness: 300, damping: 26 }}>
          <svg viewBox="0 0 26 42" aria-hidden="true"><motion.path d="M2 -4C2 14 6 21 24 21" initial={reduced ? false : { pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ delay: .05 + i * .05, duration: .4 }}/></svg>
          <Link to={to} aria-current={isHere(path, to) ? 'page' : undefined}>{label}</Link></motion.li>)}</motion.ul>}
      </li>
    })}</ul>
  </nav>
}

/** Phones: stages along the bottom, the open stage's pages along the top. */
export function StageBar() {
  const open = stageOf(useLocation().pathname)
  return <nav className="stageBar" aria-label="Stages">{stages.map(({ id, Icon, pages, label }) => <Link key={id} to={pages[0][1]} aria-label={label} aria-current={open.id === id ? 'true' : undefined}><Icon size={20}/><span>{label.split(' ').at(-1)}</span></Link>)}</nav>
}
export function PageStrip() {
  const path = useLocation().pathname, open = stageOf(path)
  return open.pages.length < 2 ? null : <nav className="pageStrip" aria-label={open.label}>{open.pages.map(([label, to]) => <Link key={to} to={to} aria-current={isHere(path, to) ? 'page' : undefined}>{label}</Link>)}</nav>
}
