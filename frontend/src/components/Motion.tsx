import React,{lazy,Suspense,useState,useEffect,useRef} from 'react'
import {animate,useReducedMotion} from 'motion/react'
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
 const ref=useRef<HTMLSpanElement>(null)
 const reduced=useReducedMotion()
 useEffect(()=>{
 const el=ref.current
 const match=/^(\d+(?:\.\d+)?)(.*)$/.exec(text)
 if(!el||!match||reduced)return
 const digits=match[1].split('.')[1]?.length||0
 const control=animate(0,Number(match[1]),{duration:.68,ease:'easeOut',onUpdate:v=>{el.textContent=v.toFixed(digits)+match[2]}})
 return ()=>control.stop()
 },[text,reduced])
 return <span ref={ref}>{text}</span>
}

