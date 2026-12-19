"use strict";
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
let current, previous = "", records = [], busy = false;
let toast, full = false, sid = "", pdf;
function resetSession() {
  sid = full ? crypto.randomUUID() : "";
}
function configureBackend() {
  full = true;
  resetSession();
  document.querySelector(".kicker").textContent = "Milvus　/　Neo4j　/　LangGraph";
  document.querySelector("footer").textContent = "仅导入获授权的非敏感材料。已配置的外部模型、存储、搜索或追踪服务可能接收数据。";
  document.querySelector("#library > p").textContent = "仅导入获授权的非敏感材料。同名文档会替换。支持 PDF、Markdown、TXT，解析后最多两万字符。";
  document.querySelector('label[for="file"]').textContent = "选择 PDF、Markdown 或 TXT 文件，也可以直接粘贴文本";
  $("file").accept += ",.pdf";
}
function setPdf(file) {
  pdf = file;
  $("body").disabled = $("name").disabled = Boolean(pdf);
}
async function uploadFile(file) {
  const form = new FormData();
  form.append("file",file);
  const response = await fetch("/api/jobs", {method:"POST",body:form});
  const job = await response.json();
  if (!response.ok) throw Error(job.error || job.detail || "导入失败");
  $("upload-status").textContent = "正在解析并建立索引…";
  for(let i=0;i<900;i++) {
    await new Promise(resolve=>setTimeout(resolve, 1000));
    const r = await api("jobs/"+job.task_id);
    if (r.status === "done") return r.result;
    if (r.status === "failed") throw Error(r.error);
  }
  throw Error("仍在处理。任务编号 "+job.task_id);
}
function warn(msg) {
  $("notice").textContent = msg;
  $("notice").hidden = false;
  clearTimeout(toast);
  toast = setTimeout(() => $("notice").hidden = true, 4500);
}
async function api(path, body) {
  const response = await fetch("/api/" + path, body === undefined ? {} :
    {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "请求失败");
  return data;
}
function fragment(p, ranked) {
  const details = el("details");
  const summary = el("summary");
  if (ranked) {
    if (!p.selected) details.className = "excluded";
    summary.append(el("span", p.score.toFixed(3), "score"));
  }
  summary.append(el("span", p.id, p.cited ? "tag active" : "tag"), " " + p.title);
  details.append(summary);
  if (ranked) {
    details.append(el("p", "BM25 " + p.bm25 + " · 余弦 " + p.cosine +
      " · RRF " + p.rrf + " · 词项覆盖 " + Math.round(p.coverage * 100) + "%"));
  }
  details.append(el("p", p.source + "　/　" + p.text));
  return details;
}
function render(d) {
  $("question").textContent = d.question;
  $("result").replaceChildren();
  $("badge").className = d.answered ? "pill" : "pill warn";
  $("badge").textContent = d.answered ? "已核对 " + d.citations.length + " 条依据" : "暂不作答";
  if (d.mode === "qwen") $("result").append(el("p",d.answer));
  if (d.mode === "extractive_invalid_generation") $("result").append(el("p","模型回复未通过引用或数字检查，以下仅显示原文。","warn"));
  for (const key of d.citations) {
    const p = d.candidates.find(x => x.id === key);
    const box = el("div", undefined, "source");
    const row = el("div", undefined, "row");
    const title = el("cite");
    title.append(el("code", key), " " + p.title);
    row.append(title, el("span", p.source + "  ·  排名 " + p.rank, "small"));
    box.append(row, el("p", p.text));
    $("result").append(box);
  }
  if (!d.answered) $("result").append(el("p", d.answer, "warn"));
  $("tip").textContent = d.missing.length ? d.reason :
    d.required.includes("A1") ? "A1 说明何时退回，P2 说明退回后能否使用。把 Top K 调为 1，可测试缺少依据时的拒答。" :
    d.answered ? "以上内容摘自本地收录的文档，请核对适用条件。" : d.reason;
  $("rewrite").textContent = (d.rewritten === d.question ? "原问题　" : "结合上轮　") + d.rewritten;
  $("channels").replaceChildren();
  const labels = {bm25:"BM25",tfidf:"TF-IDF",rules:"规则关联",dense:"BGE 向量",graph:"Neo4j",web:"网页",hyde:"HyDE"};
  for (const key of Object.keys(d.recall)) {
    const label = labels[key] || key;
    const line = el("div");
    line.append(el("b",label));
    d.recall[key].forEach(id => line.append(el("span", id, "tag")));
    if (!d.recall[key].length) line.append("无");
    $("channels").append(line);
  }
  $("rankings").replaceChildren(...d.candidates.map(p => fragment(p,true)));
  if (!d.candidates.length) $("rankings").append("没有匹配片段");
  $("checks").replaceChildren();
  for (const key of d.required) {
    const missing = d.missing.includes(key);
    $("checks").append(el("span",key + (missing ? " 缺失" : " ✓"), missing ? "warn" : "tag active"));
  }
  $("checks").append(el("p",d.reason));
  $("previous").textContent = d.context ? "可继续追问。更改右侧 Top K 时，会重新计算当前问题。" : "";
  $("history").hidden = !records.length;
  $("history-label").textContent = "本轮记录 · " + records.length;
  $("past").replaceChildren(...records.map(r => el("p",r.question + "\n" + r.answer)));
}
async function ask(question, recompute = false) {
  if (busy || !question.trim()) return;
  busy = true;
  for (const id of ["submit","k","reset"]) $(id).disabled = true;
  try {
    const before = recompute ? previous : (current?.context || "");
    const payload = {question, top_k:Number($("k").value)};
    if (full) payload.session_id = sid;
    if (!full || recompute) payload.previous = before;
    const d = await api("ask",payload);
    if (current && !recompute) records = [current,...records].slice(0,20);
    previous = before;
    current = d;
    render(d);
    if (!recompute) $("query").value = "";
  } catch (error) { warn(error.message); }
  finally {
    busy = false;
    for (const id of ["submit","k","reset"]) $(id).disabled = false;
  }
}
async function catalog() {
  const data = await api("catalog");
  if (data.backend === "milvus" && !full) configureBackend();
  $("count").textContent = data.passages.length + " 个片段";
  $("catalog").replaceChildren(...data.passages.slice().reverse().map(p=>fragment(p,false)));
  $("examples").replaceChildren();
  data.examples.forEach(question => {
    const button = el("button", question);
    button.onclick = () => ask(question);
    $("examples").append(button);
  });
  return data.examples[0];
}
for(let k=1;k<=8;k++) $("k").add(new Option(k,k,false,k===3));
$("k").onchange = () => { if (current) ask(current.question,true); };
$("ask").onsubmit = e => { e.preventDefault(); ask($("query").value); };
$("reset").onclick = () => {
  resetSession();
  current = undefined; records = []; previous = "";
  for(const id of ["question","result","tip","badge","rewrite","channels","rankings","checks","previous","past"]) $(id).replaceChildren();
  $("history").hidden = true;
  $("query").value = "";
  $("query").focus();
};
$("open-library").onclick = () => $("library").showModal();
$("close").onclick = () => $("library").close();
$("fill").onclick = () => {
  setPdf(null); $("file").value = "";
  $("name").value = "停车指南.md";
  $("body").value = "# 停车规则\n星光广场凭购物小票可免费停车三小时。";
};
$("file").onchange = async e => {
  const file = e.target.files[0];
  setPdf(null);
  if (!file) return;
  if (full && /\.pdf$/i.test(file.name)) {
    if (file.size > 8*1024*1024) return warn("文件不能超过 8 MiB");
    setPdf(file);
    $("name").value = file.name;
    $("body").value = "";
    $("upload-status").textContent = "点击导入文档后后台解析 PDF。";
    return;
  }
  try {
    if (file.size > 80000) throw Error("文件过大，请将正文缩短到两万字内。");
    $("body").value = new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    $("name").value = file.name;
    $("upload-status").textContent = "";
  } catch (error) {
    $("body").value = "";
    $("upload-status").textContent = "读取失败，请检查文件大小和 UTF-8 编码。";
  }
};
$("upload").onsubmit = async e => {
  e.preventDefault();
  try {
    document.querySelector("#upload .primary").disabled = true;
    const r = full ? await uploadFile(pdf || new File([$("body").value],$("name").value,{type:"text/plain"}))
                   : await api("import",{name:$("name").value,text:$("body").value});
    await catalog();
    $("upload-status").textContent = "已收录 " + r.chunks + " 个片段。关闭窗口即可提问。";
    if (r.name === "停车指南.md") $("query").value = "停车规则是什么？";
  } catch(error) { $("upload-status").textContent = error.message; }
  finally {document.querySelector("#upload .primary").disabled = false;}
};
catalog().then(first => ask(first)).catch(error => warn(error.message));
