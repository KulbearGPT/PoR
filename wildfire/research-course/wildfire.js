(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const week = Number(document.querySelector('main').dataset.lesson);
  const key = n => `wildfire-research-v1-${n}`;
  const fields = [...document.querySelectorAll('textarea')];
  const status = msg => document.querySelectorAll('.saved').forEach(s => s.textContent = msg);
  function loadNotes(n) {
    try { return JSON.parse(localStorage.getItem(key(n))) || {}; }
    catch { return {}; }
  }
  const notes = loadNotes(week);
  fields.forEach(field => {
    field.value = notes[field.id]?.value || '';
    field.addEventListener('input', () => {
      notes[field.id] = { label: field.labels[0].textContent, value: field.value };
      save();
    });
  });
  function save() {
    notes.title = document.querySelector('h1').textContent;
    try {
      localStorage.setItem(key(week), JSON.stringify(notes));
      status('Saved in this browser. Download your notes to take them to another device.');
    } catch { status('Browser storage is unavailable. Download this week’s notes before leaving.'); }
  }
  function download(all) {
    const lines = [];
    for (let i = 1; i <= 8; i++) {
      const data = i === week ? notes : loadNotes(i);
      if (i !== week && (!all || !data.title)) continue;
      lines.push(`Week ${i} · ${data.title || document.querySelector('h1').textContent}`);
      for (const source of ['practice','cases']) {
        if (data[source]) lines.push(`${source} · row ${data[source][0]}, column ${data[source][1]}`);
      }
      for (const field of fields) {
        const v = data[field.id];
        lines.push('', v?.label || field.labels[0].textContent, v?.value || '');
      }
      lines.push('');
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\r\n')], {type:'text/plain;charset=utf-8'}));
    a.download = 'Wildfire-' + (all ? 'research-log' : 'week-0'+week) + '.txt';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  $('export').onclick = () => download(false);
  $('all').onclick = () => download(true);
  const links = [...document.querySelectorAll('.phases a')];
  function mark() {
    let active = links[0];
    for (const link of links) if (document.querySelector(link.hash).getBoundingClientRect().top < 95) active = link;
    links.forEach(link => link === active ? link.setAttribute('aria-current','location') : link.removeAttribute('aria-current'));
  }
  window.addEventListener('scroll', mark, {passive:true});
  mark();

  const mean = xs => xs.reduce((a,b) => a+b,0)/xs.length;
  const seq = (n,f) => Array.from({length:n},(_,i) => f(i));
  const signed = v => (v>0?'+':'') + v.toFixed(4);
  const sigmoid = z => 1/(1+Math.exp(-z));
  const controls = $('controls'), display = $('display');
  const method = ['Stacked','Tuned + dropout','No dropout','No gate','Frozen fallback'];
  const years = ['2022–23','2016–17','2018–19','2020–21'];
  const state = {event:0, layer:0, forecast:0, phase:0, model:0, names:0, top:2, ref:0,
    mask:0, outage:0, candidate:0, gate:1, reveal:0, shift:4, order:[1,0,1,0]};
  function practice() {
    // Generated teaching examples. All case measurements come from the local file picker.
    const maps = [0,1].map(i => {
      const make = f => seq(56*56, j => f(Math.floor(j/56),j%56));
      const ridge = y => 25 + 6*Math.sin((y+i*7)/6) + i*5;
      const active = (y,x) => y>6 && y<49 && Math.abs(x-ridge(y))<3+(y%3);
      const fire = make((y,x) => +(active(y,x) && (y<23 || y>31)));
      const other = make((y,x) => +active(y,x-1));
      const label = make((y,x) => +active(y+1,x-4));
      const slots = make((y,x) => active(y,x-2) ? (y*3+x)%39+1 : 0);
      const baseline = make((y,x) => sigmoid(1.6-Math.abs(x-ridge(y)-2)*.4-(y>=23 && y<=31?3:0)));
      const concat = baseline.map((v,j) => (v + other[j]*.4 + slots[j]/60)/2);
      const gone = fire.map((v,j) => v&&!label[j] ? j%5===0 ? 3 : j%2===0 ? 2 : 1 : 0);
      return {r:30,c:31,fire,other,label,slots,baseline,concat,gone,
        box:i?[21,25,20,12]:[18,24,21,23]};
    });
    const grids = [0,1,2].map(m => seq(1024,j => {
      const y=Math.floor(j/32), x=j%32;
      const front=(a,b) => 2.6-.59*Math.abs(a-14-6*Math.sin(b/6));
      const block=mean(seq(16,k=>front(x-x%4+k%4,y-y%4+Math.floor(k/4))));
      return front(x,y)*[1,.1,.84][m]+block*[0,.9,.16][m]+.13*Math.sin(4*j);
    }));
    return {maps,grids,folds:[1,2,3,4,5,6],
      scores:[[.28,.31,.32,.4,.36,.33],[.27,.32,.29,.38,.35,.31],[.32,.33,.36,.39,.38,.34]],
      // A small fixed ranking for the mask exercise. 2 marks broad-only and 3 marks strict.
      tests:[0,1,2].map(m => {
        const labels=[3,1,2,1,0,1,2,0,1,0].filter(v => !m || v<4-m);
        const hits=[];
        labels.forEach((v,j) => { if(v===1) hits.push((hits.length+1)/(j+1)); });
        return [10-labels.length,labels.length,mean(hits)];
      }),
      outage:seq(5,i => [[.024+i*.003,-.022+i*.005,.032,.028],
        [-.02,-.03,-.014,-.01].map(v=>v*(1-i/4)),[.002*i,-.022+i*.005,.005,.004]]),
      maxdiff:0};
  }
  const example = practice();
  let data=example;
  const source = () => data===example ? 'practice' : 'cases';
  const initial = () => (week===4 ? loadNotes(1) : notes)[source()] || [58,65];
  let point = initial();
  function validate(input) {
    function sameShape(a,b) {
      if (Array.isArray(b)) return Array.isArray(a) && a.length===b.length && b.every((v,i)=>sameShape(a[i],v));
      if (typeof b==='object') return a && Object.keys(b).every(k=>sameShape(a[k],b[k]));
      return Number.isFinite(a);
    }
    if (input?.format!=='wildfire-lab-1' || !sameShape(input,example)) throw Error('case format');
    for (const m of input.maps) {
      if (!Number.isInteger(m.event) || !/^\d{4}-\d\d-\d\d$/.test(String(m.day))) throw Error('event');
    }
  }
  if (week!==2) {
    $('case').onchange = async e => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        if(file.size>2000000) throw Error('size');
        const doc = JSON.parse(await file.text());
        validate(doc);
        data=doc; point=initial(); render();
        $('case-file').open=false;
        $('message').textContent='Cases loaded locally.';
      } catch {
        data=example; point=initial(); render();
        $('message').textContent='Choose cases.json from your English lab pack. Showing practice values.';
      }
      e.target.value='';
    };
    $('reset').onclick=()=>{data=example;point=initial();$('message').textContent='';render();};
  }
  function options(k,labels) {
    const group=document.createElement('div');
    group.className='options';
    labels.forEach((s,i)=>{
      const button=document.createElement('button');
      button.textContent=s;
      button.setAttribute('aria-pressed',String(state[k]===i));
      button.dataset.pick=k+i;
      button.onclick=()=>{state[k]=i;render();controls.querySelector(`[data-pick="${k+i}"]`).focus({preventScroll:true});};
      group.append(button);
    });
    controls.append(group);
  }
  function bars(labels,values) {
    const scale=Math.max(.0001,...values.map(Math.abs));
    display.innerHTML=labels.map((s,i)=>`<div class="bar"><span>${s}</span><div><i style="${values[i]<0?'right:50%;background:#ba5935':'left:50%'};width:${49*Math.abs(values[i])/scale}%"></i></div><b>${signed(values[i])}</b></div>`).join('');
  }
  function map(values,n,caption,m,phase=-1,track=false,kind='score') {
    const pane=document.createElement('div'), canvas=document.createElement('canvas');
    canvas.width=canvas.height=448;
    canvas.setAttribute('aria-label',caption);
    pane.append(canvas,caption);
    display.append(pane);
    const ctx=canvas.getContext('2d'), u=448/n;
    const colors=['#101f33','#153250','#2e446e','#574179','#8b4063','#c34d45','#e36a39','#f5903a','#ffb54c','#ffda67','#fff19c'];
    values.forEach((v,j)=>{
      ctx.fillStyle=kind==='gone' ? ['#101f33','#ffe3a0','#f46a39'][v] :
        kind==='slots' && v ? `hsl(173 67% ${24+v*1.36}%)` : colors[Math.round(10*v)];
      ctx.fillRect(j%n*u,Math.floor(j/n)*u,u,u);
    });
    ctx.strokeStyle='#c2ffed';ctx.lineWidth=1.5;
    if (phase>=0) {
      for(let j=phase;j<n;j+=4) {
        ctx.beginPath();ctx.moveTo(j*u,0);ctx.lineTo(j*u,448);
        ctx.moveTo(0,j*u);ctx.lineTo(448,j*u);ctx.stroke();
      }
    }
    if (m) {
      const [r,c,h,w]=m.box;
      ctx.setLineDash([7,4]);ctx.strokeRect(c*u,r*u,w*u,h*u);ctx.setLineDash([]);
    }
    if (!track) return;
    canvas.tabIndex=0;
    canvas.setAttribute('aria-label',caption+'. Click or use arrow keys to select a cell.');
    const y=point[0]-m.r,x=point[1]-m.c;
    ctx.strokeStyle='white';
    ctx.strokeRect(x*u,0,u,448);ctx.strokeRect(0,y*u,448,u);
    ctx.strokeStyle='#00ffde';ctx.lineWidth=3;ctx.strokeRect(x*u,y*u,u,u);
    function choose(y,x) {
      point=[m.r+Math.min(55,Math.max(0,y)),m.c+Math.min(55,Math.max(0,x))];
      if(week===1){ notes[source()]=point;save(); }
      render();
      display.querySelector('canvas').focus({preventScroll:true});
    }
    canvas.onclick=e=>{
      const b=canvas.getBoundingClientRect();
      choose(Math.floor(n*(e.clientY-b.top)/b.height),Math.floor(n*(e.clientX-b.left)/b.width));
    };
    canvas.onkeydown=e=>{
      const d={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
      if (d) {e.preventDefault();choose(y+d[0],x+d[1]);}
    };
  }
  function render() {
    const s=state;
    $('origin').textContent=data===example ? 'Practice example · Illustrative values' : 'Course cases · Local file';
    controls.replaceChildren();display.replaceChildren();
    display.className=[1,3,4,6].includes(week)?'maps':'';
    let result='',key='';
    if(week===1 || week===4) {
      const first=week===1;
      if(!first) {
        options('event',['Event 1','Event 2']);
        options('layer',['S-NPP','NOAA-20','GOES']);
      }
      options('forecast',first?['Today','Score','Tomorrow']:['Baseline','Stacked','Tomorrow']);
      const m=data.maps[s.event];
      const source=['fire','other','slots'][s.layer];
      const label=['S-NPP','NOAA-20','GOES intervals'][s.layer];
      const index=(point[0]-m.r)*56+point[1]-m.c;
      const track=!s.event;
      map(m[source],56,label,m,-1,track,source);
      const target=s.forecast===2?'label':!first && s.forecast?'concat':'baseline';
      const title=target==='label'?'Tomorrow':target==='concat'?'Stacked score':'Baseline score';
      const visible=!first||s.forecast;
      if(visible)map(m[target],56,title,m,-1,track);
      else display.insertAdjacentHTML('beforeend','<div class="cover">Choose a cell and predict tomorrow’s label. Then reveal the score.</div>');
      if(data!==example)result+=`Event ${m.event} · ${m.day} · `;
      if(track)result+=`Row ${point[0]}, column ${point[1]} · ${label} ${m[source][index]}`+(visible?` · ${title} ${m[target][index].toFixed(target==='label'?0:3)}`:'');
      if(!first) {
        const [r,c,h,w]=m.box;
        const avg=mean(m[target].filter((v,j)=>j%56>=c && j%56<c+w && Math.floor(j/56)>=r && Math.floor(j/56)<r+h));
        result+=`${track?' · ':''}Window ${target==='label'?'positive fraction':'mean'} ${avg.toFixed(3)}`;
      }
      key='Each view shows 56 × 56 cells. Yellow marks detections or high scores. The dashed line bounds the fixed window. '+(track?'Click a map or use the arrow keys. Coordinates refer to the full grid. ':'')+(first?'Week four reuses the last cell you select.':'Brighter teal means more GOES half-hours with detections (0–48).');
    }
    if(week===2) {
      display.className='cards';
      s.order.forEach((v,i)=>{
        const card=document.createElement('div');
        card.className=v?'hit':'';
        card.innerHTML=`Rank ${i+1}<b>${v?'Detection':'Negative'}</b><button ${i?'':'disabled'}>Move up</button>`;
        card.querySelector('button').onclick=()=>{
          [s.order[i-1],s.order[i]]=[s.order[i],s.order[i-1]];
          s.reveal=0;render();
          display.querySelectorAll('button')[Math.max(1,i-1)].focus();
        };
        display.append(card);
      });
      options('reveal',['Hide AP','Check AP']);
      const reset=document.createElement('button');
      reset.textContent='Reset order';reset.onclick=()=>{s.order=[1,0,1,0];s.reveal=0;render();};
      controls.firstChild.append(reset);
      const ranks=[];
      s.order.forEach((v,j)=>{if(v)ranks.push(j+1);});
      result=s.reveal?`AP = (1/${ranks[0]} + 2/${ranks[1]}) ÷ 2 = ${((1/ranks[0]+2/ranks[1])/2).toFixed(3)}`:'Write the two precision fractions before checking AP.';
      key='Read left to right in rank order. Moving a card changes its place in the list.';
    }
    if(week===3) {
      options('model',['Forecast A','Forecast B','Forecast C']);
      options('phase',['Hide grid','Aligned','Shift 1','Shift 2','Shift 3']);
      options('names',['Blind view','Reveal names']);
      const z=data.grids[s.model],v=z.map(sigmoid);
      map(v,32,'Measurement grid',null,s.phase-1);
      map(v,32,'Unmarked forecast');
      const groups=[[],[]];
      for(let j=0;j<1024;j++)for(const stride of [1,32]){
        const offset=Math.floor(j/stride)%32;
        if(offset)groups[+(offset%4===s.phase-1)].push(Math.abs(z[j]-z[j-stride]));
      }
      result=s.phase?`Mean boundary jump ÷ interior jump = ${(mean(groups[1])/mean(groups[0])).toFixed(2)}`:'Find two sharp edges before adding the grid.';
      key='The 32 × 32 window stays fixed. The ratio uses raw logits in both directions. ';
      if(s.names)key+=data===example?'A is a smooth ridge, B uses block averages and C restores finer detail. Load the case file for actual network outputs.':'A is Res18, B is Swin and C is Swin with a detail path.';
    }
    if(week===5){
      const names=['Base','Shuffled','Aligned'];
      controls.append('First method');options('top',names);controls.append('Subtract');options('ref',names);
      const d=data.scores[s.top].map((v,i)=>v-data.scores[s.ref][i]);
      bars(data.folds.map(f=>'Fold '+f),d);
      result=`${names[s.top]} − ${names[s.ref]} · Mean AP difference ${signed(mean(d))}`;
      key='Each bar compares one split. In the case file each fold averages two paired seeds. Bar lengths scale to the largest absolute difference shown.';
    }
    if(week===6){
      options('mask',['Keep all','Strict','Broad']);
      const gone=data.maps[1].gone;
      map(gone.map(v=>+!!v),56,'Detected today only',null,-1,false,'gone');
      map(gone.map(v=>v>=4-s.mask?2:+!!v),56,'Flagged cells in orange',null,-1,false,'gone');
      const [removed,kept,ap]=data.tests[s.mask];
      result=`Excluded ${removed} · Retained ${kept} · Pooled AP ${ap.toFixed(4)}`;
      key=data===example?'The maps illustrate flag locations. Scores use a separate ten-cell ranking. Hits are at ranks 2, 4, 6 and 9. Strict removes rank 1. Broad also removes ranks 3 and 7.':'The maps show part of the second event. AP pools all three full 128 × 128 windows. Model scores stay fixed.';
    }
    if(week===7){
      options('outage',['Archive','All extras off','Other VIIRS off']);
      options('candidate',method);
      const v=data.outage[s.candidate][s.outage];
      bars(years,v);
      result=`${method[s.candidate]} − baseline · Worst AP difference ${signed(Math.min(...v))}`;
      key='Compare printed values across settings. Bars rescale within each view. The other VIIRS was unavailable in 2016–17.';
    }
    if(week===8){
      options('gate',['All missing','Extras available']);
      const label=document.createElement('label');
      label.innerHTML=`Correction <input type="range" min="-20" max="20" value="${s.shift}" step="1">`;
      const slider=label.firstElementChild;
      const equation=document.createElement('output');
      slider.oninput=()=>{
        s.shift=+slider.value;
        const z=2+s.gate*s.shift/10;
        equation.textContent=`2 + ${s.gate} × (${(s.shift/10).toFixed(1)}) = ${z.toFixed(1)} · Display ${sigmoid(z).toFixed(3)}`;
      };
      controls.append(label,equation);slider.oninput();
      options('reveal',['Predict first','Compare outputs']);
      if(s.reveal){
        bars(method,data.outage.map(m=>mean([m[0][0],m[0][2],m[0][3]])));
        const original=seq(128*128,i=>2*Math.sin(i/13));
        const fallback=original.map(z=>z+0*s.shift/10);
        const max=data===example?Math.max(...original.map((z,i)=>Math.abs(fallback[i]-z))):data.maxdiff;
        result=`All extras off · Maximum absolute difference across 16,384 cells = ${max}`;
        key='The bars show mean AP gains over the baseline in periods with extra observations. The equality test uses a separate fixed window with all extras off.';
      }else key='The slider changes one illustrative logit. Predict the largest absolute difference over a full window with the gate closed.';
    }
    $('reading').textContent=result;
    $('key').textContent=key;
  }
  render();
})();
