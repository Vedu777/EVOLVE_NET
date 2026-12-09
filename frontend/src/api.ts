export type Dataset = {id:string;name:string;path:string;metadata:Record<string,any>}
export type Experiment = {id:string;name:string;dataset_id:string;algorithm:string;status:string;config:Record<string,any>;progress:Record<string,any>;error?:string|null;result?:Record<string,any>|null;created_at:string}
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
export const apiBase=base
