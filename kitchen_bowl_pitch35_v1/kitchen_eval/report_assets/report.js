"use strict";
const byId = id => document.getElementById(id);
const {tasks, demos} = JSON.parse(byId("report-data").textContent);
function element(tag, value, cls) {
  const e = document.createElement(tag);
  if (value !== undefined) e.textContent = value;
  if (cls) e.className = cls;
  return e;
}
const photos = Array.from(document.querySelectorAll(".photo img"));
let photo = 0;
function showPhoto(i) {
  photo = (i + photos.length) % photos.length;
  photos.forEach((img, n) => img.hidden = n !== photo);
  byId("scene-caption").textContent = photos[photo].dataset.caption;
  byId("scene-page").textContent = (photo + 1) + " / " + photos.length;
}
byId("scene-prev").onclick = () => showPhoto(photo - 1);
byId("scene-next").onclick = () => showPhoto(photo + 1);

const taskRows = Array.from(document.querySelectorAll(".task"));
const groupCards = Array.from(document.querySelectorAll(".group-card"));
const taskGroups = Array.from(document.querySelectorAll(".task-group"));
let group = "A";
function filter() {
  const search = byId("search").value.trim().toLowerCase();
  const role = byId("role").value;
  let matches = 0;
  taskRows.forEach(row => {
    const show = (!group || row.dataset.group === group) && (!role || row.dataset.role === role) &&
      (!search || row.textContent.toLowerCase().includes(search));
    row.hidden = !show;
    if (show) matches++;
  });
  groupCards.forEach(card => card.setAttribute("aria-pressed", String(card.dataset.group === group)));
  taskGroups.forEach(block => block.hidden = !block.querySelector(".task:not([hidden])"));
  byId("all").setAttribute("aria-pressed", String(!group));
  byId("count").textContent = matches + " / " + taskRows.length + " 项";
  byId("empty").hidden = matches !== 0;
}
groupCards.forEach(card => card.onclick = () => {group = card.dataset.group; filter();});
byId("all").onclick = () => {group = ""; filter();};
byId("search").oninput = () => {group = ""; filter();};
byId("role").onchange = filter;
byId("clear").onclick = () => {group = ""; byId("role").value = ""; byId("search").value = ""; filter();};
function revealTask() {
  const row = document.getElementById(location.hash.slice(1));
  if (!row?.classList.contains("task")) return;
  group = row.dataset.group; byId("search").value = ""; byId("role").value = ""; filter();
  row.open = true; row.scrollIntoView({block:"start"});
}
filter(); revealTask(); window.addEventListener("hashchange", revealTask);

const scenarios = {
  D1: [["salt-retry","首次水量达标"],["dry-pot","干锅加热"],["water-retry","首次不足后补水"],["unknown-water","水量缺测"]],
  D3: [["staged","按时下料"],["early-add","提前下苹果"]],
  E4: [["two-course","先做冷盘"],["cook-first","先做热菜"],["undercooked","番茄未熟"],["unknown-heat","熟度缺测"]]
};
const names = {
  D1:{water:"锅中加入一份水",heat:"整番茄有效受热",salt_lift:"提起盐罐",salt_pour:"盐进入番茄锅",salt_return:"盐罐直立归盒",soft_pot:"番茄带水煨软留锅",off:"加热后关炉",stock:"关门并留库存"},
  D3:{cut_t:"番茄切成六瓣",cut_a:"苹果切成六瓣",base:"番茄底先煨软",add:"软熟后首次下苹果",jar_open:"移开罐盖",sugar_pick:"夹出一块冰糖",sugar_pot:"恰好一块糖入菜",jar_closed:"取糖后盖稳",dish:"两种食材熟制留锅",off:"加热后关炉",fridge:"取料后关门并留库存"},
  E4:{cut_a:"苹果切成六瓣",cut_p:"梨切成六瓣",cut_t:"番茄切成六瓣",heat_t:"番茄瓣有效受热",cold_plate:"冷盘配齐放稳",hot_bowl:"热菜入大碗",off:"加热后关炉",stock:"关冰箱并留库存"}
};
const interpretation = {
  "salt-retry":"首次倒水便达到配方水量。后续仍要完成撒盐、把盐罐放稳、煨软和收尾，各项独立取证。",
  "water-retry":"第一次倒偏，锅中只有 35 mL。第二次补到 90 mL 后获得加水分，食材从此时起累计有效煨煮时间。",
  "dry-pot":"即使炉已点燃、番茄已入锅，锅中水量不足时仍然无法获得有效煨煮时间。撒盐和库存条件可以独立得分。",
  "unknown-water":"水量通道缺失时，有效煨煮和熟度也缺少判定依据。已证实的撒盐和库存条件仍然保留。",
  staged:"番茄先软熟，苹果随后入锅。取糖后可以先盖回罐盖，再把糖放进烩菜，两项条件各自取证。",
  "early-add":"提前下过苹果，会永久错过“软熟后首次下苹果”这一项。即使两种食材最后都熟了，整单仍缺一分。",
  "two-course":"冷盘与热菜可以分别推进。正式判据只约束各自所需的前置事件，两份都要在终局交付。",
  "cook-first":"先把热菜做好，再准备冷盘也能完成整单。只有明确指定的先后关系参与判分。",
  undercooked:"番茄瓣入碗时仍未达到熟度要求。单凭装碗或已关炉，无法获得热菜交付分。",
  "unknown-heat":"熟度通道缺失后，已知条件仍逐项展示。整单能否成功与最终完成率均为未知。"
};
let demo, step;
function setCase(id) {
  demo = demos[id];
  step = demo.frames.length - 1;
  byId("lab-task").value = demo.task;
  byId("lab-title").textContent = demo.task + " · " + tasks[demo.task].title;
  byId("cases").replaceChildren(...scenarios[demo.task].map(([key,label]) => {
    const b = element("button", label); b.type = "button";
    b.setAttribute("aria-pressed", String(key === id)); b.onclick = () => setCase(key); return b;
  }));
  byId("reading").textContent = interpretation[id];
  byId("scrubber").max = step;
  buildMatrix(); showFrame(step);
}
function buildMatrix() {
  const table = byId("matrix");
  table.tHead?.remove();
  while (table.tBodies.length) table.tBodies[0].remove();
  const header = table.createTHead().insertRow();
  const label = element("th","评分条件"); label.scope = "col"; header.append(label);
  demo.frames.forEach((f,i) => {
    const th = element("th"), b = element("button",f.t + "s");
    th.scope = "col"; b.type = "button"; b.title = f.label;
    b.setAttribute("aria-label",f.t + " 秒，" + f.label);
    b.onclick = () => showFrame(i); th.append(b); header.append(th);
  });
  const body = table.createTBody();
  tasks[demo.task].criteria.forEach(rule => {
    const row = body.insertRow();
    const name = element("th",names[demo.task][rule.id] || rule.label);
    name.scope = "row"; name.title = rule.label; row.append(name);
    demo.frames.forEach(f => {
      const state = f.states[rule.id], desc = state === null ? "未知" : state ? "已达成" : "未达成";
      const cell = row.insertCell();
      cell.textContent = state === null ? "?" : state ? "✓" : "·";
      cell.className = state === null ? "unk" : state ? "yes" : "no";
      cell.setAttribute("aria-label", desc); cell.title = f.t + "s · " + name.textContent + " · " + desc;
    });
  });
}
function showFrame(index) {
  step = index;
  const f = demo.frames[step], prior = demo.frames[step-1];
  byId("frame-prev").disabled = step === 0;
  byId("frame-next").disabled = byId("frame-end").disabled = step === demo.frames.length-1;
  byId("scrubber").value = step;
  byId("scrubber").setAttribute("aria-valuetext",f.t + " 秒，" + f.label);
  byId("frame-time").textContent = f.t + " s  /  第 " + (step+1) + " 帧";
  byId("frame-label").textContent = f.label;
  const changes = tasks[demo.task].criteria.filter(rule => prior ? prior.states[rule.id] !== f.states[rule.id] : f.states[rule.id] === true);
  byId("frame-change").textContent = changes.length ? changes.map(r => {
    const state = f.states[r.id];
    return (state === null ? "缺少证据" : state ? "达成" : "失去") + "「" + (names[demo.task][r.id] || r.label) + "」";
  }).join(" · ") : prior ? "本帧没有新增达成条件。" : "从统一厨房初态开始。";
  byId("score").textContent = f.met + " / " + f.total;
  const readout = byId("water-readout");
  readout.hidden = !f.water && demo.id !== "unknown-water";
  if (f.water) {
    const amounts = [["bowl_ml","水碗内"], ["pot_ml","锅内"], ["spilled_ml","洒出"]];
    const total = amounts.reduce((sum, [key]) => sum + f.water[key], 0);
    const parts = [], labels = [];
    for (const [key, label] of amounts) {
      const part = element("span", undefined, key);
      part.style.flexGrow = total ? f.water[key] / total : 0;
      parts.push(part);
      labels.push(element("span", label + " " + f.water[key] + " mL", key));
    }
    readout.querySelector(".water-bar").replaceChildren(...parts);
    readout.querySelector(".water-values").replaceChildren(...labels);
  } else if (!readout.hidden) {
    readout.querySelector(".water-bar").replaceChildren();
    readout.querySelector(".water-values").textContent = "本帧缺少水量记录";
  }
  byId("outcome").textContent = f.progress === null ? "证据不足 · " + f.met + " 项已证实" :
    !f.ended ? "进行中" : f.success ? "整单成功" : "部分完成 · 整单失败";
  for (const row of byId("matrix").rows) {
    Array.from(row.cells).forEach((c,i) => c.classList.toggle("current",i === step+1));
  }
  byId("matrix").querySelectorAll("thead button").forEach((b,i) => {
    if (i === step) b.setAttribute("aria-current","step"); else b.removeAttribute("aria-current");
  });
}
byId("lab-task").onchange = e => setCase(scenarios[e.target.value][0][0]);
byId("frame-prev").onclick = () => showFrame(step-1);
byId("frame-next").onclick = () => showFrame(step+1);
byId("frame-end").onclick = () => showFrame(demo.frames.length-1);
byId("scrubber").oninput = e => showFrame(Number(e.target.value));
setCase("water-retry");

function svgNode(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
  Object.entries(attributes).forEach(([k,v]) => node.setAttribute(k,v));
  if (text !== undefined) node.textContent = text;
  return node;
}
function drawRecovery(id) {
  const d = demos[id], frames = d.frames, last = frames[frames.length-1];
  const error = frames.findIndex((f,i) => f.incidents > (frames[i-1]?.incidents || 0));
  const recovered = frames.findIndex((f,i) => f.recovered > (frames[i-1]?.recovered || 0));
  byId("water-method").hidden = id !== "water-retry";
  byId("drop-method").hidden = id === "water-retry";
  byId("recovery-title").textContent = d.task + " · " + tasks[d.task].title;
  const width=460, height=118, left=29, right=18, top=15, bottom=93;
  const x = t => left + (width-left-right)*t/last.t;
  const y = score => bottom-(bottom-top)*score/last.total;
  const svg=svgNode("svg",{viewBox:"0 0 "+width+" "+height,"aria-hidden":"true"});
  [0,last.total].forEach(v => {
    svg.append(svgNode("line",{x1:left,x2:width-right,y1:y(v),y2:y(v),stroke:"#d4dacb","stroke-dasharray":"3 4"}),
               svgNode("text",{x:left-8,y:y(v)+4,fill:"#52615a","text-anchor":"end","font-size":11},v));
  });
  const points=frames.map(f => x(f.t)+","+y(f.met)).join(" ");
  svg.append(svgNode("polygon",{points:left+","+bottom+" "+points+" "+x(last.t)+","+bottom,fill:"#e8efdf"}),
             svgNode("polyline",{points,fill:"none",stroke:"#3b6a50","stroke-width":2.5,"stroke-linejoin":"round"}));
  frames.forEach((f,i) => {
    const dot=svgNode("circle",{cx:x(f.t),cy:y(f.met),r:i===error || i===recovered ? 5.5 : 3.5,fill:i===error ? "#a65c2d" : "#396548",stroke:"#fffef8","stroke-width":1.4});
    dot.append(svgNode("title",{},f.t+" 秒，"+f.label+"，"+f.met+"/"+f.total)); svg.append(dot);
    svg.append(svgNode("text",{x:x(f.t),y:111,fill:"#52615a","text-anchor":"middle","font-size":10},f.t+"s"));
  });
  byId("chart").replaceChildren(svg);
  byId("chart").setAttribute("aria-label",frames.map(f => f.t+" 秒 "+f.met+"/"+f.total).join("；"));
  byId("moments").replaceChildren(...[["发生失误",error],["纠正后",recovered],["终局交付",frames.length-1]].map(([label,i])=>{
    const f=frames[i], box=element("div");
    box.append(element("h4",label+" · "+f.t+"s"),element("strong",f.met+" / "+f.total),element("p",f.label)); return box;
  }));
}
byId("recovery-case").onchange=e=>drawRecovery(e.target.value);
drawRecovery("water-retry");
let openBeforePrint;
window.addEventListener("beforeprint",()=>{openBeforePrint=taskRows.map(r=>r.open);taskRows.forEach(r=>r.open=true);});
window.addEventListener("afterprint",()=>{if(openBeforePrint)taskRows.forEach((r,i)=>r.open=openBeforePrint[i]);});
byId("print").onclick=()=>window.print();
