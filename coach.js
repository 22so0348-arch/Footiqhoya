/* FOOTIQ AI Coach: advisory video review. No numerical technique grade is generated. */
function coachCard(data){
  if(!data)return '';
  function list(title,items){return items&&items.length?'<div style="margin-top:10px"><b>'+title+'</b><ul>'+items.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul></div>':'';}
  return '<div class="card"><div class="row sp"><b>AI Coach review</b><span class="tag">advisory · not scored</span></div>'+list('What I noticed',data.feedback)+list('Next attempt',data.feedforward)+list('Strengths',data.strengths)+list('Observations',data.observations)+'<div class="m sm" style="margin-top:8px">Confidence: '+esc(data.confidence||'limited')+'. This is an AI review of sampled frames, not a validated coaching grade.</div>'+list('Limitations',data.limitations)+'</div>';
}
function coachMarkup(rec){
  if(!rec)return '';
  if(rec.coachResult)return coachCard(rec.coachResult);
  if(rec.coachStatus==='loading')return '<div class="card"><b>AI Coach is reviewing your recording…</b><div class="m sm">Your local movement readings are ready. The AI review is separate and will not change your session score.</div></div>';
  if(rec.coachStatus==='missing-url')return '<div class="card"><b>AI Coach not connected yet</b><div class="m sm">The Render analysis service is not responding. Your local movement readings are still available.</div><button class="btn s" onclick="go(\'balltest\')">OPEN BALL ENGINE LAB</button></div>';
  return '<div class="card"><b>AI Coach unavailable</b><div class="m sm">'+esc(rec.coachError||'The review could not be completed. Your local camera readings are still available.')+'</div><button class="btn s" onclick="retryCoach()">TRY AGAIN</button></div>';
}
async function requestCoachAnalysis(rec){
  const base=beBase();
  if(!base){rec.coachStatus='missing-url';const p=$('#coach-panel');if(p)p.innerHTML=coachMarkup(rec);return;}
  if(!rec.blob||rec.blob.size>60*1024*1024){rec.coachStatus='error';rec.coachError='The recording is too large for AI review. Your local movement readings are still saved.';const p=$('#coach-panel');if(p)p.innerHTML=coachMarkup(rec);return;}
  rec.coachStatus='loading';
  try{
    const x=DR(rec.id),fd=new FormData(),isMp4=(rec.blob.type||'').includes('mp4');
    fd.append('video',rec.blob,isMp4?'footiq-session.mp4':'footiq-session.webm');
    fd.append('context',JSON.stringify({drill_name:x.n,skill:C[x.c].n,camera_measurements:rec.rd,measurement_source:'on-device MediaPipe Pose'}));
    const response=await fetch(base+'/api/coach/analyse',{method:'POST',body:fd});
    let data={};try{data=await response.json();}catch(e){}
    if(!response.ok)throw new Error(data.detail||'AI Coach request failed ('+response.status+').');
    rec.coachResult=data;rec.coachStatus='done';
    if(rec.sessionId){const saved=S.find(q=>q.id===rec.sessionId);if(saved){saved.coach=data;save();}}
    const panel=$('#coach-panel')||$('#coach-result');if(panel)panel.innerHTML=coachCard(data);
  }catch(e){rec.coachStatus='error';rec.coachError=e.message||'Could not reach the AI Coach service.';const panel=$('#coach-panel')||$('#coach-result');if(panel)panel.innerHTML=coachMarkup(rec);}
}
function retryCoach(){if(T&&T.blob){T.coachStatus='loading';T.coachError='';const p=$('#coach-panel');if(p)p.innerHTML=coachMarkup(T);requestCoachAnalysis(T);}}
