/** M10 record boundaries. Display staging never changes scientific values. */
export const ACQUISITION_ARMS=[['frozen','No Learning'],['observation','Observation Learning'],['interaction','Success/Failure Feedback'],['teaching','Explicit Teaching'],['teaching_replay25','Teaching + Native Replay']] as const;
export const ACQUISITION_PHASES=['Speaker sends','Learner observes','Probabilities','Learner chooses','Available feedback','Recorded update'] as const;
export type AcquisitionEvent={schema_version:1;episode_id:string;interaction:number;sender_id:string;learner_id:string;group_id:number;native_replay:boolean;observation:{candidates:number[][];message:number[]};before:{probabilities:number[];sampled_action:number;greedy_prediction:number;model_sha256:string};feedback:{success?:boolean;target?:number};evidence_support:boolean[]|null;update:{condition:string;loss:number|null;applied:boolean};after:{probabilities:number[];model_sha256:string};evaluator:{target:number;correct:boolean};checkpoint_before:number};
export type AcquisitionStream={pair:number;direction:string;arm:string;count:number;chunks:string[];cases:string;evaluation:string;trace_sha256:string;provenance:{pair:{pair_seed:number;A:string;B:string};direction:string;arm:string;initial_receiver:string;final_receiver:string;train_seed:number;updates:number;trace_sha256:string;foreign_sender_checkpoint:string;native_checkpoint:string}};
export type AcquisitionManifest={schema_version:1;run:string;chunk_size:number;assets:Record<string,{sha256:string;bytes:number}>;sources:{archive:string;archive_sha256:string};source_manifest:string};
export type CurveRow={arm:string;step:number;metric:string;mean:number;low:number;high:number;pairs:number};
export type ControlRow=CurveRow&{split:string;partner:string;control:string;stratum:string};
export type AcquisitionCases={filters:Record<string,number[]>;messages:Record<string,number[]>};
export type CheckpointEvaluation={raw:number[][][];checkpoints:{step:number;probabilities:number[][];predictions:number[];messages:number[][];labels:number[];checkpoint:string}[]};
export type AcquisitionEvaluations=Record<string,CheckpointEvaluation>;
export const acquisitionFrame=(cursor:number)=>({interaction:Math.floor(cursor/6),phase:cursor%6});
export function validateAcquisitionEvents(events:AcquisitionEvent[],stream:AcquisitionStream,start:number){
 if(events.length!==Math.min(50,stream.count-start))throw Error('Incomplete interaction chunk');
 for(const[e,i]of events.map((e,i)=>[e,i] as const)){
  if(e.schema_version!==1||e.interaction!==start+i+1||e.episode_id!==`${stream.pair}-${stream.direction}-${stream.arm}-${e.interaction}`)throw Error('Interaction order or identity mismatch');
  for(const p of[e.before.probabilities,e.after.probabilities])if(p.length!==4||p.some(v=>!Number.isFinite(v)||v<0||v>1)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>1e-5)throw Error('Invalid recorded probabilities');
  if(e.observation.candidates.length!==4||e.observation.message.length!==3||Object.keys(e.observation).some(k=>!['candidates','message'].includes(k)))throw Error('Invalid learner observation');
  if(['frozen','observation'].includes(e.update.condition)&&Object.keys(e.feedback).length)throw Error('Feedback visibility violation');
  if(e.update.condition==='interaction'&&(Object.keys(e.feedback).some(k=>k!=='success')||typeof e.feedback.success!=='boolean'))throw Error('Reward-only visibility violation');
 }
 return events;
}
export function visibleAcquisition(event:AcquisitionEvent,phase:number,reveal:boolean){
 return {message:event.observation.message,candidates:phase>=1?event.observation.candidates:[],probabilities:phase>=2?event.before.probabilities:null,action:phase>=3?event.before.sampled_action:null,feedback:phase>=4?event.feedback:null,after:phase>=5?event.after:null,target:phase>=4&&reveal?event.evaluator.target:null,correct:phase>=4&&reveal?event.evaluator.correct:null};
}
/** Small LRU. Cached scientific records never mutate; stale requests cannot overwrite UI state. */
export class AcquisitionStore{
 private cache=new Map<string,Promise<unknown>>();
 constructor(readonly manifest:AcquisitionManifest,private transport:typeof fetch=(input,init)=>fetch(input,init)){}
 read<T>(name:string):Promise<T>{
  const cached=this.cache.get(name);if(cached){this.cache.delete(name);this.cache.set(name,cached);return cached as Promise<T>}
  const asset=this.manifest.assets[name];if(!asset)return Promise.reject(Error('Record unavailable in the source manifest: '+name));
  const pending=(async()=>{const r=await this.transport('./acquisition/'+name);if(!r.ok)throw Error(`Record unavailable (${r.status}): ${name}`);const bytes=await r.arrayBuffer();const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');if(hash!==asset.sha256)throw Error('Record integrity check failed: '+name);return JSON.parse(new TextDecoder().decode(bytes))})();
  this.cache.set(name,pending);if(this.cache.size>6)this.cache.delete(this.cache.keys().next().value!);
  pending.catch(()=>{if(this.cache.get(name)===pending)this.cache.delete(name)});return pending;
 }
 get cachedFiles(){return this.cache.size}
}
