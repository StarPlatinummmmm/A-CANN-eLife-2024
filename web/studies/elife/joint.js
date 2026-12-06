const mediaRoot = new URL('../../', document.baseURI);
const mazeScript = document.createElement('script');
mazeScript.src = new URL('atlas/joint-study/maze-pair.js', mediaRoot);
mazeScript.onload = () => startMaze(window.mazePair);
document.head.append(mazeScript);

async function startMaze(data) {
  const film = document.querySelector('.maze-film');
  const canvases = [...film.querySelectorAll('canvas')];
  const contexts = canvases.map(canvas => canvas.getContext('2d'));
  if (contexts.some(ctx => !ctx)) return;
  const peaks = film.querySelector('.maze-peaks');
  const controls = film.querySelector('.transport');
  const button = controls.querySelector('button');
  const slider = controls.querySelector('input');
  const output = controls.querySelector('output');
  let sheets;
  try {
    sheets = await Promise.all(['maze-pair-r.png','maze-pair-v-linear.png'].map(async name => {
      const sheet = new Image();
      sheet.src = new URL('atlas/joint-study/'+name+'?v=rate-jet', mediaRoot);
      await sheet.decode();
      return sheet;
    }));
  } catch {
    // Keep the independently rendered poster visible if the frame sheets are unavailable.
    return;
  }
  let index = data.peaks[0];
  let timer = null;
  slider.max = data.ms.length-1;
  function show(i) {
    const scale = 2.45, width = data.width*scale, height = data.height*scale;
    const x = (648-width)/2, y = 78;
    const srcX = (i%data.columns)*data.width, srcY = Math.floor(i/data.columns)*data.height;
    contexts.forEach((ctx,k) => {
      ctx.fillStyle = 'white';
      ctx.fillRect(0,0,648,548);
      ctx.drawImage(sheets[k],srcX,srcY,data.width,data.height,x,y,width,height);
      ctx.textAlign = 'center';
      ctx.fillStyle = '#182d30';
      ctx.font = '600 32px system-ui,sans-serif';
      ctx.fillText(data.ms[i]+' ms',324,34);
      ctx.font = '600 25px system-ui,sans-serif';
      ctx.fillStyle = '#365a9a'; ctx.fillText('L',x+8,y-8);
      ctx.fillStyle = '#bd4142'; ctx.fillText('R',x+width-8,y-8);
      const sy = y+scale*data.inputY[i], sx = 324-50;
      ctx.beginPath(); ctx.moveTo(sx,sy); ctx.lineTo(sx-17,sy-8);
      ctx.lineTo(sx-17,sy+8); ctx.closePath();
      ctx.strokeStyle = '#bd4142'; ctx.lineWidth = 3; ctx.stroke();
      if (k === 1) {
        ctx.beginPath();
        ctx.arc(x+(data.probe[0]+.5)*scale,y+(data.probe[1]+.5)*scale,8,0,2*Math.PI);
        ctx.strokeStyle = '#413641'; ctx.lineWidth = 4; ctx.stroke();
        ctx.strokeStyle = 'white'; ctx.lineWidth = 2; ctx.stroke();
      }
      ctx.fillStyle = '#233936';
      ctx.fillText('Cycle '+(data.cycle[i]+1),324,522);
    });
    peaks.querySelector('span').textContent = 'Right-arm probe: V = '+data.probeV[i].toFixed(3);
    index = i;
    slider.value = i;
    output.value = data.ms[i]+' ms';
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    button.textContent = 'Play';
  }
  function play() {
    if (timer !== null) return;
    timer = setInterval(() => show((index+1)%data.ms.length),1000/data.fps);
    button.textContent = 'Pause';
  }
  show(index);
  canvases.forEach(canvas => { canvas.hidden = false; });
  peaks.hidden = false;
  controls.hidden = false;
  let autoplay = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  button.onclick = () => {
    autoplay = false;
    if (timer === null) play(); else stop();
  };
  peaks.querySelectorAll('button').forEach((btn,k) => {
    btn.onclick = () => { autoplay = false; stop(); show(data.peaks[k]); };
  });
  slider.oninput = () => {
    autoplay = false;
    stop();
    show(Number(slider.value));
  };
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) stop();
      else if (autoplay) { show(0); play(); }
    }, {threshold: .25}).observe(film);
  }
}
const traceScript = document.createElement('script');
traceScript.src = new URL('atlas/joint-study/linear-trace-peak-times.js', mediaRoot);
traceScript.onload = () => startViewer(window.linearTrace);
document.head.append(traceScript);

function startViewer(d) {
  const views = Array.from(document.querySelectorAll('[data-chart]'));
  const W = 560, H = 288, left = 69, right = 528, top = 23, bottom = 222;
  const blue = '#2266cc', orange = '#b65832', text = '#253f40';
  const last = d.t.length - 1;
  const scale = (value, a, b, c, e) => c + (value - a) * (e - c) / (b - a);
  const X = (v, a, b) => scale(v, a, b, left, right);
  const Y = (v, a, b) => scale(v, a, b, bottom, top);
  const dt = d.t[1]-d.t[0];
  const timeTicks = [-1000,-500,0,500,1000];
  let frame = d.t.indexOf(0), playing = false, start;
  function line(c, x1, y1, x2, y2, color, width = 1) {
    c.beginPath(); c.moveTo(x1,y1); c.lineTo(x2,y2); c.strokeStyle=color; c.lineWidth=width; c.stroke();
  }
  function label(c,s,x,y,align='left',color=text) {
    c.font='18px system-ui,sans-serif'; c.textAlign=align; c.fillStyle=color; c.fillText(s,x,y);
  }
  function dot(c,x,y,color,triangle=false,size=5) {
    c.beginPath();
    if (triangle) { c.moveTo(x,y-size); c.lineTo(x-size,y+size); c.lineTo(x+size,y+size); c.closePath(); }
    else c.arc(x,y,size,0,2*Math.PI);
    c.fillStyle=color; c.fill();
  }
  function axes(c,xrange,yrange,xticks,yticks,xlabel,ylabel) {
    for(const t of xticks) {
      const x=X(t,...xrange); line(c,x,bottom,x,bottom+4,text); label(c,t,x,bottom+21,'center');
    }
    for(const t of yticks) {
      const y=Y(t,...yrange); line(c,left-4,y,left,y,text); label(c,t,left-8,y+5,'right');
    }
    line(c,left,top,left,bottom,text); line(c,left,bottom,right,bottom,text);
    label(c,xlabel,right,bottom+48,'right'); label(c,ylabel,left,16);
  }
  const pair = document.querySelector('.bump-plots');
  const pairCanvases = [...pair.querySelectorAll('canvas')];
  const purple = '#705685';
  const yMax = Math.ceil(d.rateScale*1000);
  function paintBumpPair(){
    pairCanvases.forEach((canvas, side)=>{
      const width=canvas.clientWidth, height=canvas.clientHeight;
      if(!width || !height)return;
      const pixelRatio=window.devicePixelRatio || 1;
      const bw=Math.round(width*pixelRatio), bh=Math.round(height*pixelRatio);
      if(canvas.width!==bw || canvas.height!==bh){canvas.width=bw;canvas.height=bh;}
      const c=canvas.getContext('2d');
      c.setTransform(bw/width,0,0,bh/height,0,0);
      c.clearRect(0,0,width,height);
      const narrow=width<270, L=narrow?32:40, R=width-27, T=28, B=height-43;
      const xMin=side?d.t[0]:-Math.PI, xMax=side?d.t[last]:Math.PI;
      const phasePlot = side===2;
      const xAt=v=>scale(v,xMin,xMax,L,R);
      const yAt=v=>phasePlot?scale(v,-100,285,B,T):scale(v,0,yMax,B,T);
      function caption(value,x,y,align='left'){
        c.fillStyle=text;c.textAlign=align;c.font=(narrow?'14':'16')+'px system-ui,sans-serif';
        c.fillText(value,x,y);
      }
      function curve(xs,ys,color,thickness){
        c.beginPath();
        ys.forEach((y,i)=>{if(i===0)c.moveTo(xAt(xs[i]),yAt(y));else c.lineTo(xAt(xs[i]),yAt(y));});
        c.strokeStyle=color;c.lineWidth=thickness;c.stroke();
      }
      caption(phasePlot?'Model phase (°)':(narrow?'Rate (×10⁻³)':'Model rate (×10⁻³)'),L,16);
      caption(side?'Time from crossing (ms)':'Preferred position (rad)',R,height-5,'right');
      for(const y of (phasePlot?[-90,0,90,180,270]:[0,yMax/2,yMax])){
        line(c,L,yAt(y),R,yAt(y),'#e3eae4');caption(y,L-5,yAt(y)+4,'right');
      }
      for(const x of (side?(width<280?[-1000,0,1000]:timeTicks):[-3,0,3])){
        line(c,xAt(x),B,xAt(x),B+4,text);caption(x,xAt(x),B+17,'center');
      }
      line(c,L,T,L,B,text);line(c,L,B,R,B,text);
      const rate=d.zeroRate[frame]*1000;
      if(side===0){
        const ys=d.activity[frame].map(v=>v/255*d.rateScale*1000);
        ys[d.zeroColumn]=rate;
        c.setLineDash([4,3]);line(c,xAt(0),T,xAt(0),B,purple);c.setLineDash([]);
        line(c,xAt(d.input[frame]),T,xAt(d.input[frame]),B,orange,2.6);
        c.save();c.beginPath();c.rect(L,T,R-L,B-T);c.clip();
        curve(d.pos,ys,blue,3.2);c.restore();
        dot(c,xAt(0),yAt(rate),purple);
      }else{
        if(!phasePlot){
          curve(d.t,zeroRates,'#d8cce3',1.4);
          curve(d.t,zeroRates.slice(0,frame+1),purple,3);
          dot(c,xAt(d.t[frame]),yAt(rate),purple);
        }
        // Both panels use the same event index, x transform, shape and reveal time.
        for(const [i,angle,forward] of d.events){
          const color=i<=frame?(forward?blue:orange):(forward?'#bcd1ef':'#dfc9be');
          dot(c,xAt(d.t[i]),yAt(phasePlot?angle:zeroRates[i]),color,!forward,narrow?2.7:4);
        }
      }
    });
  }
  const zeroRates=d.zeroRate.map(value=>value*1000);
  // Linear interpolation between recorded cells on an input-relative coordinate.
  const heat=document.createElement('canvas');
  heat.width=d.t.length; heat.height=150;
  const hc=heat.getContext('2d'), pixels=hc.createImageData(heat.width,heat.height);
  // Interpolate the channel breakpoints of the standard jet color map.
  const channels = [
    [[0,0],[.35,0],[.66,1],[.89,1],[1,.5]],
    [[0,0],[.125,0],[.375,1],[.64,1],[.91,0],[1,0]],
    [[0,.5],[.11,1],[.34,1],[.65,0],[1,0]]
  ];
  const jet = Array.from({length:256}, (_, i) => channels.map(stops => {
    const u = i / 255, j = stops.findIndex(([x]) => x >= u);
    if (!j) return Math.round(255 * stops[0][1]);
    const [x0,y0] = stops[j-1], [x1,y1] = stops[j];
    return Math.round(255 * (y0 + (y1-y0)*(u-x0)/(x1-x0)));
  }).concat(255));
  for(let t=0;t<heat.width;t++)for(let y=0;y<heat.height;y++){
    const pos=d.input[t]+scale(y,0,heat.height-1,1.15,-1.15);
    const index=(pos-d.pos[0])/(d.pos[1]-d.pos[0]);
    const i=Math.floor(index), f=index-i;
    const a=((d.activity[t][i]||0)*(1-f)+(d.activity[t][i+1]||0)*f)/255;
    const k=(y*heat.width+t)*4;
    pixels.data.set(jet[Math.round(255*a)],k);
  }
  hc.putImageData(pixels,0,0);
  function sweep(c) {
    c.drawImage(heat,left,top,right-left,bottom-top);
    const cursor=X(d.t[frame],d.t[0],d.t[last]);
    c.fillStyle='rgba(13,34,38,.62)';c.fillRect(cursor,top,right-cursor,bottom-top);
    c.setLineDash([5,4]);line(c,left,Y(0,-1.15,1.15),right,Y(0,-1.15,1.15),'#9ec0bd');c.setLineDash([]);
    line(c,cursor,top,cursor,bottom,'white',2);
    axes(c,[d.t[0],d.t[last]],[-1.15,1.15],timeTicks,[-1,0,1],'Time from crossing (ms)','Position relative to animal (rad)');
  }
  function paint() {
    for(const view of views) {
      if(view.dataset.chart==='bump'){
        paintBumpPair();
      }else{
        const c=view.querySelector('canvas').getContext('2d');
        c.setTransform(2,0,0,2,0,0);c.fillStyle='white';c.fillRect(0,0,W,H);
        sweep(c);
      }
      view.querySelector('input').value=d.t[frame];
      view.querySelector('output').value=Math.round(d.t[frame])+' ms';
      view.querySelector('button').textContent=playing?'Pause':'Play';
    }
  }
  let raf;
  function stop() {playing=false;cancelAnimationFrame(raf);}
  function tick(now) {
    // 18x slow motion. Keep all three readouts on the same biological clock.
    frame=Math.min(last,Math.round((now-start)/18/dt));
    if(frame>=last)stop();
    paint(); if(playing)raf=requestAnimationFrame(tick);
  }
  for(const v of views) {
    const canvas=v.querySelector('canvas');
    if(v.dataset.chart==='bump'){pair.hidden=false;}
    else{canvas.width=2*W;canvas.height=2*H;}
    const range=v.querySelector('input'); range.min=d.t[0];range.max=d.t[last];range.step=dt;
    range.addEventListener('input',()=>{stop();frame=Math.round((Number(range.value)-d.t[0])/dt);paint();});
    v.querySelector('button').addEventListener('click',()=>{
      if(playing)stop();
      else {if(frame>=last)frame=0;playing=true;start=performance.now()-18*(d.t[frame]-d.t[0]);raf=requestAnimationFrame(tick);}
      paint();
    });
    v.querySelector('.transport').hidden=false;canvas.hidden=false;v.querySelector('.fallback').hidden=true;
  }
  new ResizeObserver(paintBumpPair).observe(pair);
  paint();
}
