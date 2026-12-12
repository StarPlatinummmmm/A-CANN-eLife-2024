(() => {
  const box = document.querySelector('#alpha-demo');
  const dataScript = document.createElement('script');
  dataScript.src = new URL('atlas/joint-study/elife-fig2g-frames.js', mediaRoot);
  dataScript.onload = () => mount(window.alphaSlice);
  document.head.append(dataScript);

  function mount(d) {
    const blue='#2266cc', rust='#b65832', ink='#24333b', grid='#77898c';
    const names=['Traveling wave','Oscillatory tracking','Smooth tracking'];
    const notes=[
      "At weak input, adaptation drives the bump around the ring faster than the animal moves.",
      "The bump overtakes the external input but remains close enough to be drawn back, sweeping forward and backward as the animal advances.",
      "The external input entrains the bump to the animal’s speed, so the two positions advance with a nearly constant offset."
    ];
    const controls=[...box.querySelectorAll('.alpha-choices button')];
    const seek=box.querySelector('.alpha-seek'), play=box.querySelector('.alpha-play');
    const count=d.u[0].length, end=count-1;
    let choice=1, frame=0, running=!matchMedia('(prefers-reduced-motion: reduce)').matches;
    let visible=false, previous=null, elapsed=0, request=0;
    function context(selector,w,h) {
      const c=box.querySelector(selector); c.width=2*w;c.height=2*h;
      const ctx=c.getContext('2d');ctx.scale(2,2);return ctx;
    }
    const wave=context('.alpha-motion',600,510);
    function path(c,pts,color,width=1.7,fill=false) {
      c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
      if(fill){c.closePath();c.fillStyle=color;c.fill();}
      else {c.strokeStyle=color;c.lineWidth=width;c.stroke();}
    }
    function label(c,s,x,y,align='left',size=22,color=ink){
      c.textAlign=align;c.fillStyle=color;c.font=size+'px system-ui,sans-serif';c.fillText(s,x,y);
    }
    function drawMap(){
      // Fractional axes bounds and display limits from scripts/phase_poster.py.
      const marker=box.querySelector('.grid-cursor circle');
      marker.setAttribute('cx',410*(.17+.80*(d.alpha[choice]-.0495)/.111));
      marker.setAttribute('cy',360*(.74-.69*(d.m-.895)/.91));
      // Tick centers in PDF points, relative to the cropped panel's top-left.
      // x = .08 and .16 at 38.2 and 136.8; m = 1 and 1.7 at 119 and 29.5.
      const x=38.2+(d.alpha[choice]-.08)*(136.8-38.2)/.08;
      const y=119-(d.m-1)*(119-29.5)/.7;
      const point=box.querySelector('.phase-point');
      point.setAttribute('cx',x);point.setAttribute('cy',y);
      box.querySelector('.point-layer').setAttribute('aria-label',
        names[choice]+', alpha '+d.alpha[choice]+', m '+d.m);
    }
    const angleAt = index => d.x[0] + index * (d.x[1]-d.x[0]) / (d.u[0][0].length-1);
    const peakAngles = d.peakIndex.map(indices => indices.map(angleAt));
    const ringTicks = [[-Math.PI,'−π'],[-Math.PI/2,'−π/2'],[0,'0'],[Math.PI/2,'π/2'],[Math.PI,'π']];
    function mark(x,y,color){
      wave.beginPath();wave.arc(x,y,3.5,0,2*Math.PI);wave.fillStyle=color;wave.fill();
    }
    function drawFrame(){
      const w=600,h=510,l=66,r=571,top=48,b=202,ht=302,hb=446;
      const X=x=>l+(x+Math.PI)/(2*Math.PI)*(r-l);
      const time=frame*d.stepMs, stim=d.input[frame];
      const Y=v=>b-v/Math.max(d.uMax,...d.alpha)*(b-top);
      const T=i=>l+i/end*(r-l);
      const peak=peakAngles[choice][frame];
      const P=x=>hb-(x+Math.PI)/(2*Math.PI)*(hb-ht);
      wave.clearRect(0,0,w,h);
      label(wave,'Amplitude',l,30);label(wave,'Ring position (rad)',r,b+54,'right',21);
      path(wave,[[l,top],[l,b],[r,b]],grid);
      for(const [x,tick] of ringTicks) label(wave,tick,X(x),b+25,'center',20);
      const row=d.u[choice][frame], response=[],input=[];
      row.forEach((v,i)=>{
        const x=angleAt(i);
        const dist=Math.abs(x-stim), circ=Math.min(dist,2*Math.PI-dist);
        response.push([X(x),Y(v*d.uMax/255)]);
        input.push([X(x),Y(d.alpha[choice]*Math.exp(-circ*circ/(4*d.width*d.width)))]);
      });
      path(wave,[[l,b],...response,[r,b]],'#dcefe7',1,true);
      path(wave,response,blue,4.2);wave.setLineDash([5,4]);path(wave,input,rust,3.5);wave.setLineDash([]);
      mark(X(peak),Y(row[d.peakIndex[choice][frame]]*d.uMax/255),blue);
      mark(X(stim),Y(d.alpha[choice]),rust);
      label(wave,'Absolute position (rad)',l,ht-9);
      label(wave,'Cue '+stim.toFixed(2)+'    Bump '+peak.toFixed(2)+' rad',r,30,'right',18);
      for(const [x,tick] of ringTicks) label(wave,tick,l-8,P(x)+6,'right',20);
      path(wave,[[l,ht],[l,hb],[r,hb]],grid);
      for(const tick of [0,200,400,600])label(wave,tick,T(tick/d.stepMs),hb+26,'center',20);
      label(wave,'Time (ms)',r,h-9,'right',21);
      function drawRingTrace(angles,color,width,dashes){
        wave.setLineDash(dashes);
        let segment=[];
        for(let i=0;i<=frame;i++){
          if(i && Math.abs(angles[i]-angles[i-1])>Math.PI){
            path(wave,segment,color,width);
            segment=[];
          }
          segment.push([T(i),P(angles[i])]);
        }
        path(wave,segment,color,width);
        wave.setLineDash([]);
        mark(T(frame),P(angles[frame]),color);
      }
      drawRingTrace(d.input,rust,3.3,[5,4]);
      drawRingTrace(peakAngles[choice],blue,4.0,[]);
      seek.value=frame;box.querySelector('.alpha-time').value=time+' ms';
    }
    function tick(now){
      if(!running||!visible)return;
      if(previous!==null)elapsed+=Math.min(100,now-previous);
      previous=now;
      const next=Math.floor(elapsed/36)%count;
      if(next!==frame){frame=next;drawFrame();}
      request=requestAnimationFrame(tick);
    }
    function refreshClock(){
      cancelAnimationFrame(request);previous=null;elapsed=frame*36;
      play.textContent=running?'Pause':'Play';
      if(running&&visible)request=requestAnimationFrame(tick);
    }
    function select(i){
      choice=i;
      controls.forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));
      box.querySelector('.alpha-regime').textContent=names[i];
      box.querySelector('.alpha-reading').textContent=notes[i];
      drawMap();drawFrame();
    }
    seek.max=end;
    seek.oninput=()=>{running=false;frame=Number(seek.value);refreshClock();drawFrame();};
    play.onclick=()=>{running=!running;refreshClock();};
    controls.forEach((button,i)=>button.onclick=()=>select(i));
    for(const selector of ['.alpha-choices','.transport','.alpha-motion']){
      box.querySelector(selector).hidden=false;
    }
    box.querySelector('.motion-poster').hidden=true;
    select(choice);refreshClock();
    new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;refreshClock();}).observe(box);
  }
})();
