/* FOOTIQ on-device biomechanics review.
   No external AI/API call. Only reports measurements already computed by MediaPipe Pose.
   It never invents ball speed, spin, 3D trajectory, or a technique score. */
function coachCard(data){
  if(!data)return '';
  function list(title,items){return items&&items.length?'<div style="margin-top:10px"><b>'+title+'</b><ul>'+items.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul></div>':'';}
  return '<div class="card"><div class="row sp"><b>FOOTIQ biomechanics review</b><span class="tag">on-device · advisory</span></div>'+list('Measured observations',data.observations)+list('What this may mean',data.feedback)+list('Next attempt',data.feedforward)+list('Limitations',data.limitations)+'<div class="m sm" style="margin-top:8px">Evidence confidence: '+esc(data.confidence||'limited')+'. No validated technique grade is issued.</div></div>';
}
function coachMarkup(rec){
  if(!rec)return '';
  if(rec.coachResult)return coachCard(rec.coachResult);
  if(rec.coachStatus==='loading')return '<div class="card"><b>Preparing your biomechanics review…</b><div class="m sm">Measurements are calculated on this device. Your video is not sent to an AI service.</div></div>';
  if(rec.coachStatus==='error')return '<div class="card"><b>Review unavailable</b><div class="m sm">'+esc(rec.coachError||'The movement readings could not be reviewed.')+'</div></div>';
  return '';
}
function requestCoachAnalysis(rec){
  const rd=rec&&rec.rd||{};
  const labels={
    sup:'Support-leg knee angle at peak foot speed',
    pos:'Trunk lean at peak foot speed',
    bal:'Variation in trunk lean during the movement',
    spd:'Peak foot speed relative to body length',
    fol:'Foot rise after peak foot speed'
  };
  const units={sup:'°',pos:'°',bal:'°',spd:'body-lengths/second',fol:'body-lengths'};
  const observations=Object.keys(labels).filter(k=>Number.isFinite(Number(rd[k]))).map(k=>labels[k]+': '+rd[k]+' '+units[k]);
  const count=observations.length;
  const feedback=[
    count+' pose-derived movement measurement'+(count===1?' was':'s were')+' captured from the visible body landmarks.',
    'These values describe this recording. They are not proof that a movement is technically correct or incorrect.'
  ];
  const feedforward=[
    'For a fair comparison, repeat the same drill from the same camera angle and distance.',
    'Keep the whole body visible, use good lighting, and record one clear repetition.',
    'Compare changes across attempts rather than chasing a universal joint-angle target.'
  ];
  const limitations=[
    'This camera analysis does not directly identify exact foot-to-ball contact.',
    'Hip rotation, ankle stiffness, applied force and muscle activity are not measured by these readings.',
    'Ball speed, spin rate and 3D trajectory are not calculated by this pose-only review.'
  ];
  rec.coachResult={
    ok:true,observations,feedback,feedforward,
    strengths:[],
    confidence:count>=3?'medium':'limited',
    limitations,
    technique_score:null,
    source:'on-device MediaPipe Pose',
    review_required:true
  };
  rec.coachStatus='done';
  if(rec.sessionId&&typeof S!=='undefined'){
    const saved=S.find(q=>q.id===rec.sessionId);
    if(saved){saved.coach=rec.coachResult;save();}
  }
  const panel=$('#coach-panel')||$('#coach-result');
  if(panel)panel.innerHTML=coachCard(rec.coachResult);
}
function retryCoach(){
  if(T){T.coachStatus='loading';T.coachError='';const p=$('#coach-panel');if(p)p.innerHTML=coachMarkup(T);requestCoachAnalysis(T);}
}
