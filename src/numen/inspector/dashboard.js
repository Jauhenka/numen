const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const ms = value => value == null ? '—' : value.toFixed(2) + ' ms';
function bar(key, text, value) {
  const row = document.createElement('div');
  row.className = 'row';
  row.textContent = key;
  const label = document.createElement('span');
  label.textContent = text;
  const meter = document.createElement('meter');
  meter.setAttribute('aria-label', key);
  meter.value = value;
  row.append(label);
  return [row, meter];
}
function render(data) {
  for (const key of ['character','expression','camera','tracks','memory','recalled','segments','delivery']) {
    el(key).textContent = data[key] ?? '—';
  }
  el('revision').textContent = 'Revision ' + data.revision;
  el('ttft').textContent = ms(data.ttft);
  el('status').textContent = data.node ? data.node + '…' : data.status;
  el('affect').replaceChildren(...Object.entries(data.affect).flatMap(([k,v]) =>
    bar(k, v.toFixed(2), k === 'valence' ? (v+1)/2 : v)));
  const total = Object.values(data.nodes).reduce((a,b)=>a+b,0) || 1;
  el('nodes').replaceChildren(...['ingest','decide','generate','validate'].flatMap(k =>
    bar(k, data.node === k ? 'running' : ms(data.nodes[k]), (data.nodes[k] || 0)/total)));
  el('empty').hidden = data.events.length > 0;
  el('events').replaceChildren(...data.events.map(item => {
    const tr = document.createElement('tr');
    for (const text of [item.revision,item.event,item.status,ms(item.ms)]) {
      tr.insertCell().textContent = text;
    }
    return tr;
  }));
  const peak = Math.max(1, ...data.events.map(e => e.ms));
  el('chart').replaceChildren(...data.events.map((item,i) => {
    const rect = document.createElementNS('http://www.w3.org/2000/svg','rect');
    const height = Math.max(2, item.ms/peak*72);
    for (const [k,v] of Object.entries({x:(data.events.length-1-i)*20,y:74-height,height,width:15,rx:2})) {
      rect.setAttribute(k,v);
    }
    return rect;
  }));
}
let previous;
async function poll() {
  try {
    const response = await fetch('/snapshot',{headers:{Authorization:'Bearer '+token},signal:AbortSignal.timeout(2500)});
    if (!response.ok) throw new Error();
    const text = await response.text();
    if (text !== previous) render(JSON.parse(text));
    previous = text;
    el('connection').textContent = 'Live';
    el('connection').className = 'live';
  } catch {
    el('connection').textContent = 'Disconnected';
    el('connection').className = '';
  }
  setTimeout(poll, 300);
}
poll();
