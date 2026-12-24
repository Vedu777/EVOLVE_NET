import React,{lazy,Suspense,useState,useEffect,useRef} from 'react'
import {motion,useReducedMotion} from 'motion/react'
const Scene=lazy(()=>import('./Scene'))
class Fallback extends React.Component<{children:React.ReactNode}>{
 state={failed:false}
 static getDerivedStateFromError(){return {failed:true}}
 render(){return this.state.failed?null:this.props.children}
}
export function Network(){
 const ref=useRef<HTMLDivElement>(null)
 const [visible,setVisible]=useState(false)
 const reduced=useReducedMotion()
 useEffect(()=>{
 let onscreen=false
 const update=()=>setVisible(onscreen&&!document.hidden)
 const observer=new IntersectionObserver(([entry])=>{onscreen=entry.isIntersecting;update()})
 observer.observe(ref.current!)
 document.addEventListener('visibilitychange',update)
 return()=>{observer.disconnect();document.removeEventListener('visibilitychange',update)}
 },[])
 const [loaded,load]=useState(false)
 useEffect(()=>{if(visible)load(true)},[visible])
 return <div className="network" ref={ref} aria-hidden="true"><Fallback><Suspense fallback={null}>{loaded&&<Scene active={visible&&!reduced}/>}</Suspense></Fallback></div>
}
export function NumberReadout({text}:{text:string}){
 const reduced=useReducedMotion()
 return <motion.span key={text} style={{display:'inline-block',fontVariantNumeric:'tabular-nums'}}
   initial={reduced?false:{y:6,scale:.95,opacity:.7}}
   animate={{y:0,scale:1,opacity:1}}
   transition={{type:'spring',stiffness:240,damping:18}}>{text}</motion.span>
}
