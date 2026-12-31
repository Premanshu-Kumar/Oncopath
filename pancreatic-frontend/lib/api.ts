export type ModelInfo = { name:string; display_name:string; input_shape:number[]; is_loaded:boolean; description:string };
export type Prediction = { prediction_id:string; pancreas_found:boolean; tumour_found:boolean; model_used:string; inference_time_ms:number; bounding_boxes:{x:number;y:number;width:number;height:number}[]; overlay_base64:string };
export type BatchItem = {slice_index:number;filename:string;pancreas_found:boolean;tumour_found:boolean;tumour_pixels:number;rank:number};
export type BatchResult = {batch_id:string;total_slices:number;flagged_count:number;slices:BatchItem[]};
const API = (process.env.NEXT_PUBLIC_API_URL !== undefined ? process.env.NEXT_PUBLIC_API_URL : '').replace(/\/$/, '');
async function request<T>(path:string, init?:RequestInit):Promise<T>{ const r=await fetch(`${API}${path}`,init); if(!r.ok){let msg=`Request failed (${r.status})`; try{const d=await r.json();msg=d.detail||msg}catch{} throw new Error(msg)} return r.json(); }
export const api={
  models:()=>request<{default_model:string;total_models:number;models:ModelInfo[]}>('/api/models'),
  health:()=>request<{status:string;version:string;loaded_models:string[];gpu_available:boolean;timestamp:string}>('/api/health'),
  predict:(file:File)=>{const f=new FormData();f.append('file',file);return request<Prediction>('/api/predict',{method:'POST',body:f})},
  batch:(files:File[])=>{const f=new FormData();files.forEach(x=>f.append('files',x));return request<BatchResult>('/api/predict/batch',{method:'POST',body:f})},
  reportUrl:(p:Prediction,patient='PATIENT-001')=>`${API}/api/report/download?${new URLSearchParams({prediction_id:p.prediction_id,patient_id:patient})}`
};
export {API};
