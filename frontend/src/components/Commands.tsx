import { motion, useReducedMotion } from 'motion/react'
import { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { Search } from 'lucide-react'

export function Commands({ pages }: { pages: readonly (readonly [string,string,unknown])[] }) {
 const dialog=useRef<HTMLDialogElement>(null)
 const [query,setQuery]=useState('')
 const navigate=useNavigate()
 function open(){setQuery('');dialog.current?.showModal();dialog.current?.querySelector('input')?.focus()}
 useEffect(()=>{
   const keys=(e:KeyboardEvent)=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();open()}}
   window.addEventListener('keydown',keys)
   return ()=>window.removeEventListener('keydown',keys)
 },[])
 const matches=pages.filter(([label])=>label.toLowerCase().includes(query.trim().toLowerCase()))
 function go(path:string){dialog.current?.close();navigate(path)}
 return <><button className="finder" aria-label="Find a page" onClick={open}><Search size={16}/><span>Find a page</span><kbd>Ctrl K</kbd></button>
 <dialog className="palette" aria-label="Find a page" ref={dialog} onClick={e=>{if(e.target===dialog.current)dialog.current.close()}}>
 <div><input aria-label="Search pages" placeholder="Where do you want to go?" value={query} onChange={e=>setQuery(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&matches.length)go(matches[0][1])}}/>
 {matches.map(([label,path])=><button key={path} onClick={()=>go(path)}>{label}</button>)}
 {!matches.length&&<p>No matching pages. Try “search” or “model”.</p>}</div></dialog></>
}

export function Transition({children}:{children:React.ReactNode}){
 const reduced=useReducedMotion()
 return <motion.div className="route" initial={reduced?false:{opacity:0,y:12}} animate={{opacity:1,y:0}} transition={{duration:.34}}>{children}</motion.div>
}

