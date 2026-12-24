import {motion,useReducedMotion} from 'motion/react'
export function NumberReadout({text}:{text:string}){
 const reduced=useReducedMotion()
 return <motion.span key={text} style={{display:'inline-block',fontVariantNumeric:'tabular-nums'}}
   initial={reduced?false:{y:6,scale:.95,opacity:.7}}
   animate={{y:0,scale:1,opacity:1}}
   transition={{type:'spring',stiffness:240,damping:18}}>{text}</motion.span>
}
