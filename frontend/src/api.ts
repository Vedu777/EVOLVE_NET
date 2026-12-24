export type Dataset = {id:string;name:string;metadata:Record<string,any>;created_at?:string}
export type Experiment = {id:string;name:string;dataset_id:string;algorithm:string;status:string;config:Record<string,any>;progress:Record<string,any>;error?:string|null;result?:Record<string,any>|null;created_at:string;group_id?:string|null;notes?:string;tags?:string[];resumable_evaluations?:number}
const base=(import.meta.env.VITE_API_URL||'http://127.0.0.1:8000').replace(/\/$/,'')
export class ApiError extends Error { constructor(message:string,public status:number){super(message)} }
export async function api<T>(path:string, options:RequestInit={}, token?:string):Promise<T>{
  const headers=new Headers(options.headers)
  if(options.body && !(options.body instanceof FormData)) headers.set('Content-Type','application/json')
  if(token) headers.set('Authorization',`Bearer ${token}`)
  let response:Response
  try{response=await fetch(`${base}${path}`,{...options,headers})}catch{throw new ApiError('Cannot reach the EVOLVE-NET API. Check that the backend is running and the API URL is correct.',0)}
  if(response.status===204)return undefined as T
  const payload=await response.json().catch(()=>({detail:response.statusText}))
  if(!response.ok)throw new ApiError(typeof payload.detail==='string'?payload.detail:JSON.stringify(payload.detail||payload),response.status)
  return payload as T
}
export function uploadDataset(file:File,name:string,token:string|undefined,onProgress:(progress:number)=>void):Promise<Dataset>{
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest();xhr.open('POST',`${base}/api/v1/datasets/upload?name=${encodeURIComponent(name)}`)
    if(token)xhr.setRequestHeader('Authorization',`Bearer ${token}`)
    xhr.upload.onprogress=event=>{if(event.lengthComputable)onProgress(Math.round(event.loaded/event.total*100))}
    xhr.onerror=()=>reject(new ApiError('Upload failed because the EVOLVE-NET API could not be reached.',0))
    xhr.onload=()=>{let payload:any={};try{payload=JSON.parse(xhr.responseText)}catch{}
      if(xhr.status>=200&&xhr.status<300)resolve(payload as Dataset)
      else reject(new ApiError(typeof payload.detail==='string'?payload.detail:JSON.stringify(payload.detail||payload),xhr.status))}
    const body=new FormData();body.append('file',file);xhr.send(body)
  })
}
export const apiBase=base

export async function apiBlob(path:string, token?:string):Promise<Blob>{
  const headers=new Headers()
  if(token) headers.set('Authorization',`Bearer ${token}`)
  const response=await fetch(`${base}${path}`,{headers})
  if(!response.ok)throw new ApiError(response.statusText,response.status)
  return response.blob()
}
