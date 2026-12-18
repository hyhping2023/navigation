"use strict";
const {tasks, demos, dock} = window.KITCHEN_DATA;
const byId = id => document.getElementById(id);
const findTask = id => tasks.find(task => task.id === id);
const kindNames = {terminal:"终态", event:"事件"};
const groups = [...new Set(tasks.map(task => task.group))];
let group = "", selectedTask = "A2";
let demo = demos.find(item => item.id === "two-course"), step = 0;

function node(tag, value, cls) {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  if (cls) el.className = cls;
  return el;
}
function button(text, cls, handler) {
  const el = node("button", text, cls);
  el.type = "button";
  el.addEventListener("click", handler);
  return el;
}
function option(text, value) {
  const opt = node("option", text);
  opt.value = value;
  return opt;
}

byId("category-count").textContent = groups.length;
byId("diagnostic-count").textContent = tasks.filter(t => t.role === "诊断").length;
byId("order-count").textContent = tasks.filter(t => t.role === "工单").length;
byId("reset-copy").textContent = `L1 从冰箱前 (${dock.xy.join(", ")} m, ${dock.yaw_deg}°) 开始，双手空载。冰箱关门，两颗番茄在搁板上。A 桌的餐具从下至上为盘、盆、大碗、小碗。B 桌有苹果、梨和炉架上的空锅，炉旁有一只独立的大水碗，装有 200 mL 清水，长方形收纳盒里放着盐罐和盖好的冰糖罐。`;
const views = [
  ["overview.png","双工位全景","双臂机器人停靠在冰箱桌与炉具桌前"],
  ["water-bowl.png","定量加水工位","炉旁盛清水的大水碗与可夹持的碗沿"],
  ["seasonings.png","炉旁的调料盒","长方形收纳盒里的盐罐和盖好的冰糖罐"],
  ["seasonings-open.png","糖罐内部","移开罐盖后可见三块独立冰糖"],
  ["stack-side.png","餐具叠放","盘、洗菜盆、大碗和小碗的侧视图"],
  ["fridge-grasp.png","冰箱开门验证","夹爪实际握住冰箱把手的验证姿态"]
];
let viewIndex = 0;
function changeView(delta) {
  viewIndex = (viewIndex + delta + views.length) % views.length;
  const [file, title, alt] = views[viewIndex];
  const img = byId("scene-image");
  img.src = "../review/" + file;
  img.alt = alt;
  byId("scene-caption").textContent = title;
  byId("scene-index").textContent = `${viewIndex + 1} / ${views.length}`;
}
byId("scene-back").onclick = () => changeView(-1);
byId("scene-next").onclick = () => changeView(1);

for (const code of ["", ...groups]) {
  const chip = button(code ? tasks.find(task => task.group === code).category : "全部任务", "chip", () => {
    group = code;
    renderList();
  });
  chip.dataset.group = code;
  byId("groups").append(chip);
}
function renderDetail(task) {
  const panel = byId("task-detail");
  panel.replaceChildren();
  if (!task) {
    panel.append(node("p","调整筛选条件后，可以查看任务指令和评分条件。","empty"));
    return;
  }
  const head = node("div",undefined,"detail-head");
  head.append(node("span",task.id,"task-code"), node("span",task.category), node("span","/"), node("span",task.role));
  if (task.requires?.length) {
    head.append(node("span",task.requires.join("、"),"flag"));
  }
  panel.append(head, node("h3",task.title), node("p",task.instruction,"instruction"),
    node("h4",`评分条件 · ${task.criteria.length} 项`));
  const list = node("ul",undefined,"rules");
  task.criteria.forEach(rule => {
    const li = node("li");
    li.append(node("span",kindNames[rule.kind],"rule-kind " + rule.kind), node("span",rule.label));
    list.append(li);
  });
  const detail = node("details");
  detail.append(node("summary","原始验收条件"), node("p",task.acceptance));
  panel.append(list, detail);
  const example = demos.find(d => d.task === task.id);
  if (example) {
    const link = node("a","查看本题评分推演 ↓","text-link");
    link.href = "#scoring";
    link.onclick = () => selectDemo(example.id);
    panel.append(link);
  }
}
function renderList() {
  const query = byId("search").value.trim().toLowerCase();
  const role = byId("role").value;
  const process = byId("process").value;
  byId("groups").querySelectorAll("button").forEach(chip =>
    chip.setAttribute("aria-pressed", String(chip.dataset.group === group)));
  const matches = tasks.filter(task => (!group || task.group === group) &&
    (role === "全部角色" || task.role === role) && (!process || task.requires?.includes(process)) &&
    [task.id,task.title,task.instruction,task.acceptance,task.category].join(" ").toLowerCase().includes(query));
  if (!matches.some(t => t.id === selectedTask)) selectedTask = matches[0]?.id;
  const list = byId("task-list");
  list.replaceChildren();
  byId("task-count").textContent = `${matches.length} / ${tasks.length} 项任务`;
  for (const task of matches) {
    const row = button("", "task-row", () => {
      selectedTask = task.id;
      list.querySelectorAll("button").forEach(el => el.setAttribute("aria-pressed",String(el === row)));
      renderDetail(task);
    });
    row.setAttribute("aria-pressed",String(selectedTask === task.id));
    row.append(node("span",task.id,"task-code"),node("b",task.title),node("small",task.role));
    list.append(row);
  }
  if (!matches.length) {
    const empty = node("div","没有匹配的任务。","empty");
    empty.append(document.createElement("br"),button("清除筛选","outline",() => {
      group = ""; byId("role").selectedIndex = byId("process").selectedIndex = 0; byId("search").value = ""; renderList();
    }));
    list.append(empty);
  }
  renderDetail(findTask(selectedTask));
  const active = list.querySelector('[aria-pressed="true"]');
  if (active) list.scrollTop += active.getBoundingClientRect().top - list.getBoundingClientRect().top;
}
byId("search").addEventListener("input",renderList);
byId("role").addEventListener("change",renderList);
byId("process").addEventListener("change",renderList);
renderList();

for (const id of new Set(demos.map(d => d.task))) byId("demo-task").append(option(id + " · " + findTask(id).title,id));
function selectDemo(id) {
  demo = demos.find(d => d.id === id);
  step = 0;
  byId("demo-task").value = demo.task;
  const choice = byId("demo-choice");
  choice.replaceChildren(...demos.filter(d => d.task === demo.task).map(d => option(d.name,d.id)));
  choice.value = demo.id;
  drawStep();
}
function drawStep() {
  const frame = demo.frames[step], task = findTask(demo.task);
  byId("demo-title").textContent = demo.task + " · " + task.title;
  byId("demo-desc").textContent = demo.description;
  byId("step-number").textContent = `第 ${step + 1} / ${demo.frames.length} 帧`;
  byId("step-label").textContent = frame.label;
  const ticks = byId("ticks");
  if (ticks.dataset.demo !== demo.id) {
    ticks.replaceChildren(...demo.frames.map((f,i) => {
      const b = button("","tick",() => {step = i; drawStep();});
      b.title = `${i + 1} · ${f.label}`;
      b.setAttribute("aria-label",b.title);
      return b;
    }));
    ticks.dataset.demo = demo.id;
  }
  [...ticks.children].forEach((b,i) => {
    b.classList.toggle("visited",i < step);
    if (i === step) b.setAttribute("aria-current","step");
    else b.removeAttribute("aria-current");
  });
  byId("prev-step").disabled = step === 0;
  byId("next-step").disabled = byId("last-step").disabled = step === demo.frames.length - 1;
  byId("fraction").textContent = `${frame.met} / ${frame.total}`;
  byId("outcome").textContent = frame.progress === null ? "证据不足" :
    (!frame.ended ? "进行中" : frame.success ? "整单成功" : frame.met ? "部分完成" : "未完成");
  byId("bar-fill").style.width = (frame.met / frame.total * 100) + "%";
  byId("trace-rules").replaceChildren(...task.criteria.map(rule => {
    const state = frame.states[rule.id], li = node("li");
    const icon = node("span", state === true ? "✓" : state === false ? "−" : "?",
      "state " + (state === true ? "met" : state === null ? "unknown" : ""));
    icon.setAttribute("aria-label",state === true ? "已达成" : state === false ? "未达成" : "证据缺失");
    li.append(icon,node("span",rule.label));
    return li;
  }));
  byId("incident").textContent = `已记录错误 ${frame.incidents} 次 · 已恢复 ${frame.recovered} 次`;
}
byId("demo-task").onchange = e => selectDemo(demos.find(d => d.task === e.target.value).id);
byId("demo-choice").onchange = e => selectDemo(e.target.value);
byId("prev-step").onclick = () => {if (step > 0) {step--; drawStep();}};
byId("next-step").onclick = () => {if (step < demo.frames.length - 1) {step++; drawStep();}};
byId("last-step").onclick = () => {step = demo.frames.length - 1; drawStep();};
selectDemo(demo.id);
