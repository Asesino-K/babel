import React,{useEffect,useRef,useState} from 'react';
import type {Exhibition,Row} from './types';
import {Evolution,ObjectGlyph} from './scenes';
import SketchIcon from './SketchIcon';
import LearningJourney from './LearningJourney';
import Laboratory from './Laboratory';
import Acquisition from './Acquisition';
import SimulationScene from './SimulationScene';
import {frame,STAGES,percent,measured,messageCounts,type History,type NeuralEvent,type SimulatorData,type Source} from './simulatorModel';
import {usePlayback,type PlaybackControls} from './usePlayback';
import './simulator.css';

const NARRATION=[
  'The Sender observes one object. Its position among the Receiver’s candidates is never supplied.',
  'Ten observed features enter a learned object encoder. The target index is absent from this network.',
  'A GRU produces three discrete token IDs. Their meanings were not assigned by the designer.',
  'Only these three IDs cross the channel. No object features or target index travel with them.',
  'The Receiver’s GRU encodes the message. It observes its own candidate features independently.',
  'Candidate embeddings are compared with the message representation. Scores precede access to the label.',
  'The Receiver selects the candidate with the largest logit. It has not been shown the correct position.',
  'The evaluator now compares the prediction with the target. A training label enters loss only at this point.',
  'A replay is not a training update. Live sessions record an optimizer step after the captured prediction.',
  'The next recorded episode has its own candidates and message. No prediction is interpolated between episodes.'
];

function Evidence({sources,children}:{sources:Source[];children?:React.ReactNode}) {
  return <details className="sim-evidence"><summary>Inspect evidence & provenance</summary>{children}{[...new Map(sources.map(s=>[s.path,s])).values()].map(s=><p key={s.path}><code>{s.path}</code><span>SHA-256 {s.sha256??'Pending final stream manifest'}</span>{s.note&&<span>{s.note}</span>}</p>)}</details>;
}

function Transport({controls,events}:{controls:PlaybackControls;events:NeuralEvent[]}) {
  const f=frame(controls.cursor,events);if(!f)return null;
  const {dispatch}=controls;
  return <section className="sim-transport" aria-label="Playback controls">
    <div className="sim-transport-row">
      <button aria-label="Step backward" disabled={!controls.cursor} onClick={()=>dispatch({type:'seek',cursor:controls.cursor-1})}><span className="sim-back"><SketchIcon name="arrow"/></span></button>
      <button className="sim-primary" aria-label={controls.playing?'Pause playback':'Play playback'} onClick={()=>{if(!controls.playing)controls.surface.current?.scrollIntoView({block:'nearest',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});dispatch({type:'toggle'})}}>{controls.playing?'Pause':'Play sequence'}</button>
      <button aria-label="Step forward" disabled={controls.cursor===events.length*10-1} onClick={()=>dispatch({type:'seek',cursor:controls.cursor+1})}><SketchIcon name="arrow"/></button>
      <label>Speed<select value={controls.speed} onChange={e=>controls.setSpeed(Number(e.target.value))}>{[.5,1,2,4].map(s=><option key={s} value={s}>{s}×</option>)}</select></label>
      <label className="sim-episode">Episode<select value={f.episode} onChange={e=>dispatch({type:'seek',cursor:Number(e.target.value)*10})}>{events.map((e,i)=><option key={e.id} value={i}>{e.origin==='live'?`Update ${e.training_step}`:`Record ${e.episode+1}`}</option>)}</select></label>
      <output>{f.stage+1} / 10 · {STAGES[f.stage]}</output>
    </div>
    <label className="sim-seek">Sequence timeline<input aria-label="Sequence timeline" type="range" min={0} max={events.length*10-1} value={controls.cursor} onChange={e=>dispatch({type:'seek',cursor:Number(e.target.value)})}/></label>
    <ol className="sim-stages">{STAGES.map((s,i)=><li key={s}><button aria-current={i===f.stage?'step':undefined} onClick={()=>dispatch({type:'seek',cursor:f.episode*10+i})}>{s}</button></li>)}</ol>
  </section>;
}

export function Communication({event:e,stage,compact=false}:{event:NeuralEvent;stage:number;compact?:boolean}) {
  const scored=stage>=5,chosen=stage>=6,feedback=stage>=7;
  return <div className={`sim-communication ${compact?'sim-compact':''}`} data-stage={stage}>
    <section className="sim-observation" aria-label="Sender observation">
      <h3>{e.direction[0]} · Sender</h3><p>Target observation</p>
      <div className="sim-specimen"><ObjectGlyph object={e.target_object}/></div>
      <p className="sim-role-note">Object features only<br/>No candidate position</p>
      <div className={`sim-encoding ${stage>=1?'is-reached':''}`}><SketchIcon name="eye"/><span>10 features → encoder → GRU</span></div>
    </section>
    <section className="sim-transmission" aria-label="Discrete communication channel">
      <h3>The discrete channel</h3>
      <div className={`sim-token-sill ${stage>=2?'is-reached':''}`} key={e.id+String(stage>=2)}>{e.message.map((t,i)=><span key={i} className={stage>=2?'token-visible':''} style={{animationDelay:`${i*110}ms`}}><b>{stage>=2?t:'—'}</b><small>{stage>=2?`Token ${t}`:'Not sent'}</small></span>)}</div>
      <div className={`sim-crossing ${stage===3?'is-crossing':''}`} aria-hidden="true"><i/><i/><i/></div>
      <p>{stage<2?'Waiting for the Sender':'Three learned IDs. No fixed dictionary.'}</p>
      <small>Motion illustrates order, not neural timing.</small>
    </section>
    <section className="sim-interpretation" aria-label="Receiver candidates">
      <h3>{e.direction[1]} · Receiver</h3><p>Candidates & message only</p>
      <div className="sim-candidate-set">{e.candidate_objects.map((o,i)=><div key={i} className={`sim-candidate ${chosen&&i===e.prediction?'is-predicted':''} ${feedback&&i===e.correct_target?'is-target':''}`}>
        <span className="sim-candidate-id">Candidate {i}</span><ObjectGlyph object={o}/>
        {scored&&e.trace?<span className="sim-score">p {e.trace.candidate_probabilities[i].toFixed(3)}</span>:<span className="sim-score">{scored?'Score not recorded':'Awaiting scoring'}</span>}
        {chosen&&i===e.prediction&&<strong>Receiver choice</strong>}{feedback&&i===e.correct_target&&<em>Evaluator target</em>}
      </div>)}</div>
    </section>
  </div>;
}

export function NeuralInspection({event:e,stage}:{event:NeuralEvent;stage:number}) {
  const [selected,setSelected]=useState(0);
  const blocks=['Input features','Sender encoder','GRU generation','Discrete IDs','Receiver GRU','Candidate scoring','Prediction'];
  const required=[0,1,2,3,4,5,6];
  const vectors=[e.sender_observation,e.trace?.sender_encoded,e.trace?.sender_states.at(-1),e.message,e.trace?.receiver_state,e.trace?.candidate_logits];
  const values=stage>=required[selected]?vectors[selected]:null;
  const scale=values?Math.max(...values.map(Math.abs),.00001):1;
  return <details className="sim-neural"><summary><SketchIcon name="route"/> Inspect the neural pathway <span>{e.trace?'Measured vectors available':'Schematic · activations unavailable'}</span></summary>
    <div className="sim-network-path" aria-label="Neural architecture">{blocks.map((b,i)=><button key={b} aria-pressed={selected===i} onClick={()=>setSelected(i)}><span>{b}</span><small>{['10 observed features','Linear + ReLU','3 × GRUCell','Vocabulary 8','GRU hidden 64','4 dot products','Argmax choice'][i]}</small></button>)}</div>
    <p>{stage<required[selected]?'Advance the sequence to inspect this stage.':selected===6?'The Receiver selects the highest-scoring candidate before evaluator feedback.':selected===3?'Actual token IDs, with no predefined semantics.':e.trace||selected===0?'Actual vector from this episode; bar magnitude normalized to this vector’s largest absolute value. Positive and negative values carry + / − signs.':'Historical activations unavailable. Architecture is schematic; no activation is invented.'}</p>
    {selected===6&&stage>=6&&<p className="sim-prediction-inspection">{e.prediction===null?'Receiver prediction not recorded':`Receiver chose candidate ${e.prediction}`}</p>}
    {values&&<div className="sim-vector" aria-label={blocks[selected]+' measured values'}>{values.map((v,i)=><div key={i} title={`Feature ${i}: ${v}`}><i style={{transform:`scaleY(${Math.abs(v)/scale})`}} className={v<0?'negative':''}/><span>{v>=0?'+':'−'}{Math.abs(v).toFixed(2)}</span></div>)}</div>}
    {e.trace&&stage>=2&&selected===2&&<details><summary>All three GRU states and vocabulary logits</summary><pre>{JSON.stringify({states:e.trace.sender_states,token_logits:e.trace.token_logits},null,2)}</pre></details>}
  </details>;
}

function EpisodeReading({event:e,stage,recording=false}:{event:NeuralEvent;stage:number;recording?:boolean}) {
  return <div className="sim-reading"><div><h2>{STAGES[stage]}</h2><p>{NARRATION[stage]}</p></div><div className="sim-feedback" aria-live="polite">
    {stage>=7?<><strong>{e.correct?'Correct reference':'Reference missed'}</strong><span>Prediction {e.prediction??'not recorded'} · target {e.correct_target}</span><span>Episode loss: {measured(e.loss)}</span><span>Reward: {measured(e.reward)}</span></>:<><strong>{recording?'Recorded training replay':e.origin==='live'?'New local training':'Historical replay'}</strong><span>Prediction {stage>=6?(e.prediction??'not recorded'):'not yet revealed'}</span></>}
    {stage>=8&&<span>{e.parameter_update.applied?recording?'Recorded optimizer update · both agents':'Both agents updated after this prediction':'No parameter update · evaluation only'}</span>}
  </div></div>;
}

function EpisodeEvidence({event:e}:{event:NeuralEvent}) {
  return <Evidence sources={e.provenance}><p>{e.experiment_id} · {e.run_id} · seed {e.seed}. Sender {e.sender_id}; Receiver {e.receiver_id}. {e.checkpoint_steps&&`Selected Sender step ${e.checkpoint_steps.sender}; Receiver ${e.checkpoint_steps.receiver??'contact snapshot'}.`}</p><p>{e.evidence.trace.replaceAll('_',' ')}. Labels and target annotations belong to the evaluator, never the Receiver input. These outcomes do not establish compositional language.</p><details><summary>Complete structured event</summary><pre>{JSON.stringify(e,null,2)}</pre></details></Evidence>;
}

function Distribution({events}:{events:NeuralEvent[]}) {
  const counts=messageCounts(events);
  return <details className="sim-distribution"><summary>Message distribution · {events.length} displayed episodes</summary><p>Counts in this excerpt only; not the population’s complete language.</p><div>{counts.map(([message,count])=><p key={message}><span>{message}</span><meter min={0} max={events.length} value={count}/><b>{count}</b></p>)}</div></details>;
}

function Replay({data}:{data:SimulatorData}) {
  const [sender,setSender]=useState('A'),[receiver,setReceiver]=useState('A');
  const direction=sender+receiver;
  const events=data.episodes.filter(e=>e.direction===direction);
  const controls=usePlayback(events.length*10,direction);
  const f=frame(controls.cursor,events)!;
  return <><div className="sim-selection"><label>Sender population<select value={sender} onChange={e=>setSender(e.target.value)}><option>A</option><option>B</option></select></label><label>Receiver population<select value={receiver} onChange={e=>setReceiver(e.target.value)}><option>A</option><option>B</option></select></label><p>Saved checkpoints · frozen inference<br/>Neural traces recomputed and checked against recorded outcomes</p></div>
    <Transport controls={controls} events={events}/><div ref={controls.surface}><Communication event={f.event} stage={f.stage}/><EpisodeReading event={f.event} stage={f.stage}/></div>
    <NeuralInspection event={f.event} stage={f.stage}/><Distribution events={events}/><EpisodeEvidence event={f.event}/>
  </>;
}

function HistoryPlot({histories,index}:{histories:History[];index:number}) {
  return <div><svg className="sim-chart" viewBox="0 0 700 220" role="img" aria-label="Recorded validation accuracy by training update, populations A solid and B dashed"><text x="18" y="18">Validation accuracy</text>{[0,.5,1].map(y=><g key={y}><text x="18" y={185-y*130}>{y*100}%</text><path className="chart-guide" d={`M65 ${180-y*130}H675`}/></g>)}{histories.map((h,i)=><g key={h.population} className={`series-${i}`}><polyline points={h.records.map(r=>`${65+r.step/1000*600},${180-Number(r.validation_accuracy)*130}`).join(' ')}/>{h.records.map((r,j)=><circle key={r.step} cx={65+r.step/1000*600} cy={180-Number(r.validation_accuracy)*130} r={j===index?6:3}/>)}</g>)}{[0,200,400,600,800,1000].map(x=><text x={65+x/1000*600} y="207" key={x} textAnchor="middle">{x}</text>)}</svg><div className="sim-chart-legend"><span>Population A · solid</span><span>Population B · dashed</span></div></div>;
}

function Independent({data}:{data:SimulatorData}) {
  const [snapshot,setSnapshot]=useState(0);
  const a=data.episodes.filter(e=>e.direction==='AA'),b=data.episodes.filter(e=>e.direction==='BB');
  const controls=usePlayback(a.length*10,'independent');const f=frame(controls.cursor,a)!;
  return <><div className="sim-comparison"><h2>Two beginnings, no contact.</h2><p>Independently initialized dyads, seeds {data.histories.map(h=>h.seed).join(' and ')}. Shared playback presents identical held-out candidate sets. The metric cursor below does not reconstruct missing weights.</p></div>
    <Transport controls={controls} events={a}/><div className="sim-paired-room" ref={controls.surface}>{[a[f.episode],b[f.episode]].map((e,i)=><section key={e.id}><div className="sim-pair-label"><h3>Population {i?'B':'A'}</h3><span>Selected weights · step {data.histories[i].selected_step}</span></div><Communication event={e} stage={f.stage} compact/><p className="sim-pair-outcome">{STAGES[f.stage]}{f.stage>=7?` · ${e.correct?'correct':'incorrect'}`:''}</p></section>)}</div>
    <section className="sim-training-history"><div><h2>Recorded learning histories</h2><label>Shared training-metric cursor<input aria-label="Shared training-metric cursor" type="range" min="0" max={data.histories[0].records.length-1} value={snapshot} onChange={e=>setSnapshot(Number(e.target.value))}/></label><p>Observed points only. Lines connect samples; no intermediate model state is asserted.</p></div><HistoryPlot histories={data.histories} index={snapshot}/></section>
    <div className="sim-history-values">{data.histories.map(h=>{const r=h.records[snapshot];return <section key={h.population}><h3>Population {h.population} · update {r.step}</h3><dl><div><dt>Batch loss</dt><dd>{measured(r.loss)}</dd></div><div><dt>Sampled training accuracy</dt><dd>{percent(r.sampled_train_accuracy)}</dd></div><div><dt>Validation accuracy</dt><dd>{percent(r.validation_accuracy)}</dd></div></dl><p>Message for this shared target: <b>{(h.population==='A'?a:b)[f.episode].message.join(' / ')}</b><br/>From selected checkpoint, not from metric cursor.</p></section>})}</div>
    <Evidence sources={data.histories.flatMap(h=>[h.source,h.checkpoint])}/><EpisodeEvidence event={b[f.episode]}/><EpisodeEvidence event={a[f.episode]}/>
  </>;
}

const CONDITIONS=[['C0','No contact'],['C1','Frozen exposure'],['C2','Joint attention'],['C3','Label-only training'],['C4','Shuffled grounding']];
const BUDGETS=[0,50,200,1000,5000];
function ContactHistory({exhibition,condition,budget}:{exhibition:Exhibition;condition:string;budget:number}) {
  const row=(metric:string,b:number)=>exhibition.contact.find(r=>r.condition===condition&&r.budget===b&&r.metric===metric);
  const cross=row('cross',budget),retention=row('retention',budget);
  const interval=(r:Row|undefined)=>r?`${percent(r.low)}–${percent(r.high)} pair-bootstrap interval`:'Not recorded';
  const start=Number(row('retention',0)?.mean),end=Number(row('retention',5000)?.mean);
  return <section className="sim-contact-history"><div><h2>Learning a partner.<br/>Keeping an old one?</h2><p>{condition==='C2'?`In this recorded condition, retention changes from ${percent(start)} to ${percent(end)} by 5,000 contacts. Foreign task improvement can accompany forgetting.`:'Compare foreign communication with original-partner retention; the control may show little adaptation.'}</p><p>Ten-pair means, not the single episode above. Budget spacing is categorical. No intermediate predictions are generated.</p></div><div><svg className="sim-chart" viewBox="0 0 600 230" role="img" aria-label="Foreign accuracy and original partner retention at five recorded contact budgets">{[0,.5,1].map(y=><g key={y}><text x="0" y={177-y*130}>{y*100}%</text><path className="chart-guide" d={`M45 ${172-y*130}H575`}/></g>)}{['cross','retention'].map((m,i)=><g key={m} className={`series-${i}`}><polyline points={BUDGETS.map((b,j)=>`${55+j*125},${172-Number(row(m,b)?.mean)*130}`).join(' ')}/>{BUDGETS.map((b,j)=><circle key={b} cx={55+j*125} cy={172-Number(row(m,b)?.mean)*130} r={budget===b?6:3}/>)}</g>)}{BUDGETS.map((b,j)=><text key={b} x={55+j*125} y="202" textAnchor="middle">{b}</text>)}</svg><div className="sim-chart-legend"><span>Foreign communication</span><span>Original-partner retention</span></div><dl><div><dt>Foreign accuracy · {budget} contacts</dt><dd>{percent(cross?.mean)}</dd><small>{interval(cross)}</small></div><div><dt>Original-partner retention</dt><dd>{percent(retention?.mean)}</dd><small>{interval(retention)}</small></div></dl>{condition==='C3'&&<p>Matched zero-message evaluation: {percent(row('constant',budget)?.mean)} · {interval(row('constant',budget))}. Cross accuracy above uses real foreign messages.</p>}</div></section>;
}

function FirstContact({data,exhibition}:{data:SimulatorData;exhibition:Exhibition}) {
  const [sender,setSender]=useState('A'),[receiver,setReceiver]=useState('B'),[condition,setCondition]=useState('C2'),[budget,setBudget]=useState(0);
  const direction=sender+receiver,foreign=sender!==receiver;
  const events=foreign?data.contact_episodes.filter(e=>e.direction===direction&&e.condition===condition&&e.contact_budget===budget):data.episodes.filter(e=>e.direction===direction);
  const controls=usePlayback(events.length*10,direction+condition+budget);const f=frame(controls.cursor,events);
  return <><div className="sim-selection"><label>Sender population<select value={sender} onChange={e=>setSender(e.target.value)}><option>A</option><option>B</option></select></label><label>Receiver population<select value={receiver} onChange={e=>setReceiver(e.target.value)}><option>A</option><option>B</option></select></label><label>Contact condition<select disabled={!foreign} value={condition} onChange={e=>setCondition(e.target.value)}>{CONDITIONS.map(([id,label])=><option key={id} value={id}>{label}</option>)}</select></label><button className="sim-primary" onClick={()=>{controls.dispatch({type:'seek',cursor:0});controls.dispatch({type:'toggle'})}}>Initiate recorded attempt</button></div>
    {foreign?<><div className="sim-budgets" aria-label="Contact snapshot budget">{BUDGETS.map(b=><button key={b} aria-pressed={budget===b} onClick={()=>setBudget(b)}>{b.toLocaleString()} contacts</button>)}</div><p className="sim-context">{condition==='C2'?'Pointing reveals the referent to the learner during grounding; evaluator labels supervise Receiver updates. Evaluation never points out the target.':condition==='C3'?'Labels supervise Receiver updates with zero messages during training. This cross replay evaluates real foreign messages: a distribution shift. The matched zero-message baseline is shown separately below.':condition==='C4'?'Grounding pairs are shuffled; target labels still supervise the Receiver. Normal messages are used in cross evaluation.':'Both agents are frozen. Exposure itself is not a parameter update.'} Sender stays frozen in every condition.</p></>:<p className="sim-context">Within-population M2 reference. No M3.1 adaptation is defined for this pairing.</p>}
    {f?<><Transport controls={controls} events={events}/><div ref={controls.surface}><Communication event={f.event} stage={f.stage}/><EpisodeReading event={f.event} stage={f.stage}/></div><NeuralInspection event={f.event} stage={f.stage}/><EpisodeEvidence event={f.event}/></>:<p role="status">No recorded episode exists for this selection. No replacement is simulated.</p>}
    {foreign&&<><ContactHistory exhibition={exhibition} condition={condition} budget={budget}/><Evidence sources={[{path:'outputs/m31-5c14f2171b9c/summary.csv',sha256:exhibition.sources['outputs/m31-5c14f2171b9c/summary.csv']}]}/></>}
  </>;
}

function Live() {
  const [available,setAvailable]=useState<boolean|null>(null),[seed,setSeed]=useState(41),[updates,setUpdates]=useState(100),[events,setEvents]=useState<NeuralEvent[]>([]),[session,setSession]=useState(''),[status,setStatus]=useState('idle'),[error,setError]=useState(''),[result,setResult]=useState<Record<string,unknown>|null>(null);
  const [sessionConfig,setSessionConfig]=useState<{seed:number;updates:number}|null>(null);
  const [recording,setRecording]=useState(false),[loadingRecording,setLoadingRecording]=useState(false);
  const stream=useRef<EventSource|null>(null),active=useRef('');
  const local=['127.0.0.1','localhost'].includes(location.hostname);
  const api=local?(['4173','4174','5173'].includes(location.port)?'http://127.0.0.1:8765':''):null;
  const controls=usePlayback(events.length*10,session);const f=frame(controls.cursor,events);
  const running=status==='starting'||status==='running'||status==='stopping';
  useEffect(()=>{
    if(api===null){setAvailable(false);return}
    const controller=new AbortController();fetch(api+'/api/health',{signal:controller.signal}).then(r=>{if(!r.ok)throw Error();return r.json()}).then(()=>setAvailable(true)).catch(()=>setAvailable(false));
    const stopOnLeave=()=>{if(active.current)fetch(api+'/api/sessions/'+active.current+'/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{})};
    window.addEventListener('pagehide',stopOnLeave);
    return()=>{controller.abort();stream.current?.close();window.removeEventListener('pagehide',stopOnLeave);stopOnLeave()};
  },[api]);
  async function start() {
    setError('');setStatus('starting');setResult(null);
    try{
      const response=await fetch(api+'/api/sessions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed,updates})});
      const data=await response.json();if(!response.ok)throw Error(data.error);
      setSession(data.session_id);setSessionConfig(data.config);setRecording(false);active.current=data.session_id;setEvents([]);setStatus('running');
      stream.current?.close();const es=new EventSource(api+'/api/sessions/'+data.session_id+'/events');stream.current=es;
      es.addEventListener('episode',message=>{if(active.current!==data.session_id)return;const event=JSON.parse((message as MessageEvent).data) as NeuralEvent;setEvents(prev=>prev.some(e=>e.id===event.id)?prev:[...prev,event])});
      es.addEventListener('finished',message=>{if(active.current===data.session_id){const value=JSON.parse((message as MessageEvent).data);setStatus(value.status);setResult(value);active.current=''}es.close()});
      es.onerror=()=>{setError('Event stream interrupted. Reconnecting with the last event ID; playback remains available.')};
      es.onopen=()=>setError('');
    }catch(e){setError(String(e));setStatus('failed')}
  }
  async function stop() {
    setStatus('stopping');setError('');
    try{const r=await fetch(api+'/api/sessions/'+session+'/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});if(!r.ok)throw Error('Stop request failed');setResult(await r.json())}catch(e){setStatus('running');setError(String(e))}
  }
  async function loadRecording() {
    setError('');setLoadingRecording(true);
    try{
      const response=await fetch('./training-demo.json');if(!response.ok)throw Error('Training recording is unavailable');
      const data=await response.json();if(data.schema_version!==1||!data.recording||!data.events?.length)throw Error('Unsupported training recording');
      stream.current?.close();setSession(data.run_id);setSessionConfig(data.config);setEvents(data.events);
      setRecording(true);setStatus('recorded');setResult(data.status);controls.dispatch({type:'seek',cursor:0});
    }catch(e){setError(String(e))}finally{setLoadingRecording(false)}
  }
  const latest=events.at(-1),initial=events[0]?.initial_evaluation;
  const val=events.filter(e=>e.metrics?.validation_accuracy!=null).map(e=>e.metrics!);
  const recordedBudget=sessionConfig?.updates??updates;
  return <><div className="sim-live-intro"><h2>A real, small experiment.</h2><p>Fresh Sender and Receiver, discrete straight-through Gumbel training, one CPU thread. Maximum 500 updates / 120 seconds, batch 32, 512 training examples and 128 held-out validation examples. This demonstration is not a multi-seed research conclusion.</p></div>
    <div className="sim-selection"><label>Random seed<input type="number" min={0} max={2147483647} value={seed} disabled={running} onChange={e=>setSeed(Number(e.target.value))}/></label><label>Update budget<input type="number" min={1} max={500} value={updates} disabled={running} onChange={e=>setUpdates(Number(e.target.value))}/></label><button className="sim-primary" disabled={!available||running||loadingRecording||!Number.isInteger(seed)||seed<0||seed>2147483647||!Number.isInteger(updates)||updates<1||updates>500} onClick={start}>Start real training</button><button disabled={!running||status==='stopping'} onClick={stop}>Stop session</button><output role="status">{recording?`Recorded replay · ${events.length} actual updates`:available===null?'Checking local backend…':!available?'Local backend offline':`${status} · ${events.length} recorded updates`}</output></div>
    <div className="sim-recorded-option"><button disabled={running||loadingRecording} onClick={loadRecording}>{loadingRecording?'Opening recording…':'Replay a real training run'}</button><p>150 recorded PyTorch updates, seed 41. Available online; replay does not start training.</p></div>
    {available===false&&<div className="sim-local-help"><p>Live training requires the local Python server. Historical replay works without it. From the project directory:</p><pre>PYTHONPATH=src .venv/bin/python -m babel.simulator_server</pre><p>Then open <a href="http://127.0.0.1:8765/?simulator=live">the local training room</a>. No browser-generated “learning” substitutes for PyTorch execution.</p></div>}
    {error&&<p className="sim-error" role="alert">{error}</p>}
    {f?<><div className="sim-live-status"><span>{recording?'Recorded PyTorch demonstration':'New local experiment'} · {session} · seed {sessionConfig?.seed} · budget {recordedBudget}</span><span>Latest batch loss {measured(latest?.metrics?.loss)} · validation {percent(val.at(-1)?.validation_accuracy)}</span></div><Transport controls={controls} events={events}/><div ref={controls.surface}><Communication event={f.event} stage={f.stage}/><EpisodeReading event={f.event} stage={f.stage} recording={recording}/></div><NeuralInspection event={f.event} stage={f.stage}/><section className="sim-live-metrics"><h2>Measured learning, separate from playback.</h2><p>Initial held-out accuracy {percent(initial?.validation_accuracy)}. Latest measured validation {percent(val.at(-1)?.validation_accuracy)}. Validation is measured after update 1, every 10 updates, and the final budget. Playback displays one pre-update episode per batch.</p><svg className="sim-chart" viewBox="0 0 700 200" role="img" aria-label="Live held-out validation accuracy at measured updates"><text x="8" y="20">Validation accuracy</text><text x="8" y="53">100%</text><text x="8" y="165">0%</text><g className="series-0"><polyline points={val.map(r=>`${65+r.step/recordedBudget*600},${160-Number(r.validation_accuracy)*110}`).join(' ')}/>{val.map(r=><circle key={r.step} cx={65+r.step/recordedBudget*600} cy={160-Number(r.validation_accuracy)*110} r={3}/>)}</g><text x="65" y="190">0 updates</text><text x="600" y="190">{recordedBudget} updates</text></svg><details><summary>All recorded batch losses and measured validation points</summary><table><thead><tr><th>Update</th><th>Batch loss</th><th>Batch accuracy</th><th>Validation accuracy</th></tr></thead><tbody>{events.map(e=><tr key={e.id}><td>{e.training_step}</td><td>{measured(e.metrics?.loss)}</td><td>{percent(e.metrics?.sampled_train_accuracy)}</td><td>{percent(e.metrics?.validation_accuracy)}</td></tr>)}</tbody></table></details></section><Distribution events={events}/><EpisodeEvidence event={f.event}/></>:<div className="sim-idle"><SketchIcon name="laboratory"/><p>{running?'Initializing the isolated PyTorch worker…':'Start a session to observe actual forward passes and parameter updates.'}</p></div>}
    {result&&<details className="sim-evidence"><summary>Session completion & artifact manifest</summary><pre>{JSON.stringify(result,null,2)}</pre><p>Artifacts: outputs/simulator/{session}/. events.jsonl, config.json, splits.json, checkpoint.pt and SHA-256 manifest.json are retained independently of historical records.</p></details>}
  </>;
}

const ARCHIVE_VIEWS=[['animation','Simulation','eye'],['journey','Measured record','laboratory'],['replay','Communication','message'],['independent','Independent origins','book'],['contact','First contact','route'],['live','Live training','laboratory'],['generations','Inheritance','table']] as const;
const LAB_ROOMS=[['neural','Neural Laboratory','laboratory'],['genesis','Language Genesis','eye'],['atlas','Civilization Atlas','atlas'],['first-contact','First Contact','route'],['protocol','Protocol Explorer','message'],['evolution','Language Evolution','book']] as const;
const VIEWS=[['animation','Simulation','eye'],['acquisition','Language Acquisition','message'],...LAB_ROOMS] as const;
const TITLES:Record<string,string>={acquisition:'Learning an unfamiliar language.',neural:'Inside a single exchange.',genesis:'A convention takes shape.',atlas:'Two ways to name a world.','first-contact':'Learning across a boundary.',protocol:'The dictionary of a protocol.',evolution:'What survives the next generation?'};
export default function Simulator() {
  const query=new URLSearchParams(location.search).get('simulator');
  const [view,setView]=useState([...VIEWS,...ARCHIVE_VIEWS].some(v=>v[0]===query)?query!:'animation');
  const [data,setData]=useState<SimulatorData|null>(null),[exhibition,setExhibition]=useState<Exhibition|null>(null),[error,setError]=useState('');
  useEffect(()=>{if(view==='acquisition'||view==='animation'||view==='journey'||LAB_ROOMS.some(v=>v[0]===view)||data&&exhibition)return;const controller=new AbortController();Promise.all([fetch('./simulator.json',{signal:controller.signal}).then(r=>{if(!r.ok)throw Error('Simulator export is unavailable');return r.json()}),fetch('./exhibition.json',{signal:controller.signal}).then(r=>{if(!r.ok)throw Error('Exhibition export is unavailable');return r.json()})]).then(([d,e])=>{if(d.schema_version!==1)throw Error('Unsupported simulator schema');setData(d);setExhibition(e)}).catch(e=>{if(e.name!=='AbortError')setError(String(e))});return()=>controller.abort()},[view]);
  useEffect(()=>{const listener=()=>setView(new URLSearchParams(location.search).get('simulator')||'animation');window.addEventListener('popstate',listener);return()=>window.removeEventListener('popstate',listener)},[]);
  function navigate(next:string){history.pushState(null,'',`?simulator=${next}`);setView(next)}
  return <div className="babel-simulator" data-room={view}><a href="#sim-main" className="sim-skip">Skip to simulator</a><header className="sim-header"><a className="sim-wordmark" href="?simulator=animation">BABEL</a><span>An Atlas of Artificial Civilizations</span><a className="sim-fallback" href="./index.html?legacy=1"><SketchIcon name="return"/> Original Observatory</a></header>
    <nav className="sim-nav" aria-label="Simulator rooms">{VIEWS.map(([id,label,icon])=><a href={`?simulator=${id}`} key={id} aria-current={view===id?'page':undefined} onClick={e=>{if(e.button===0&&!e.metaKey&&!e.ctrlKey&&!e.shiftKey&&!e.altKey){e.preventDefault();navigate(id)}}}><SketchIcon name={icon}/>{label}</a>)}</nav>
    <main id="sim-main"><div className="sim-heading"><h1>{TITLES[view]??(view==='animation'?'Two worlds. A first encounter.':view==='journey'?'From signals to contact.':view==='independent'?'Independent origins':view==='contact'?'Across the threshold':view==='live'?'The learning room':view==='generations'?'A language inherited':'Watch a message become a choice.')}</h1><p>{view==='animation'?'An animated simulation of learning and contact':view==='journey'?'Recorded measurements & computation':view==='live'?'Real PyTorch · local sessions & recorded runs':'Historical evidence · interactive scientific replay'}</p></div>
      {view==='acquisition'?<Acquisition/>:LAB_ROOMS.some(v=>v[0]===view)?<Laboratory key={view} room={view}/>:view==='animation'?<SimulationScene/>:view==='journey'?<LearningJourney/>:error?<div role="alert"><p>{error}</p><p>Regenerate simulator.json with scripts/export_simulator.py, or open the Original Observatory.</p><button onClick={()=>location.reload()}>Retry loading records</button></div>:!data||!exhibition?<p role="status">Opening the experimental archive…</p>:view==='replay'?<Replay data={data}/>:view==='independent'?<Independent data={data}/>:view==='contact'?<FirstContact data={data} exhibition={exhibition}/>:view==='live'?<Live/>:<div className="sim-inheritance"><p>Recorded fresh-generation transmission. This room retains the original, artifact-backed controls; it does not synthesize unrecorded descendant episodes.</p><Evolution data={exhibition}/></div>}
    </main><footer className="sim-footer"><details className="lab-archive-links"><summary>Preserved recordings & original tools</summary>{ARCHIVE_VIEWS.filter(v=>v[0]!=='animation').map(([id,label])=><a key={id} href={`?simulator=${id}`}>{label}</a>)}</details><span>Architecture is illustrative. Measurements have provenance.</span><p>Successful coordination does not establish compositional language or general semantic understanding. Artificial populations do not reconstruct human language history.</p><a href="./index.html?legacy=1">Return to the original Observatory</a></footer></div>;
}
