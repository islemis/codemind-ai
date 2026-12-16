/* CodeMind AI — interface web (servie par FastAPI sur /app). */

const API = new URLSearchParams(location.search).get("api") || window.CODEMIND_API_URL || "http://localhost:8000";
const DEFAULT_PROJECT = "C:/Users/ASUS/Desktop/projects/AlloService/AlloService-main";
const EVIDENCE_VISIBLE = 6;

const SUGGESTIONS = [
  ["Authentification", "How does user registration work, from the controller to the database?"],
  ["JWT", "Which claims are stored in the JWT token and how is it signed?"],
  ["Sécurité", "Which endpoints are public and which require a role?"],
  ["Données", "How is OffreDto assembled from an Offre entity?"],
];

const $ = (id) => document.getElementById(id);
const state = { conversationId: null, conversations: [], busy: false, turns: 0 };

/* ---------------- API ---------------- */

async function api(method, path, body) {
  let response;
  try {
    response = await fetch(API + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError("Backend injoignable", `Rien ne répond sur ${API}. Lance : python -m uvicorn backend.main:app --port 8000`);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const titles = { 429: "Limite Groq atteinte", 413: "Requête trop grande pour Groq", 404: "Introuvable", 400: "Requête invalide", 503: "Groq injoignable" };
    throw new ApiError(titles[response.status] || `Erreur ${response.status}`, typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data));
  }
  return data;
}
class ApiError extends Error {
  constructor(title, detail) { super(detail); this.title = title; }
}

/* ---------------- Helpers ---------------- */

const projectPath = () => $("projectPath").value.trim();
const baseName = (p) => (p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop();
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function el(tag, cls, html) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 1800);
}

function renderMarkdown(text) {
  // Retirer les marqueurs de citation internes du modele (ex: 【File.java#L1-L5】)
  const clean = String(text || "").replace(/【[^】]*】/g, "");
  const html = window.marked ? marked.parse(clean, { gfm: true, breaks: false }) : escapeHtml(clean);
  return window.DOMPurify ? DOMPurify.sanitize(html) : html;
}

function enhanceCode(root) {
  root.querySelectorAll("pre code").forEach((block) => {
    if (window.hljs) {
      try { hljs.highlightElement(block); } catch { /* langue inconnue */ }
    }
    const btn = el("button", "copy-code", "Copier");
    btn.type = "button";
    btn.onclick = () => navigator.clipboard.writeText(block.innerText).then(() => toast("Code copié"));
    block.parentElement.appendChild(btn);
  });
}

function relativeGroup(iso) {
  const d = new Date(iso);
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const diff = Math.round((today - new Date(d.getFullYear(), d.getMonth(), d.getDate())) / 86400000);
  if (diff <= 0) return "Aujourd'hui";
  if (diff === 1) return "Hier";
  if (diff < 7) return "Cette semaine";
  return d.toLocaleDateString("fr-FR", { month: "long", year: "numeric" });
}
const timeOf = (iso) => new Date(iso).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });

/* ---------------- Historique ---------------- */

async function loadHistory() {
  try {
    const data = await api("GET", `/conversations?project_path=${encodeURIComponent(projectPath())}`);
    state.conversations = data.conversations || [];
    setApi(true);
  } catch (error) {
    state.conversations = [];
    setApi(error.title !== "Backend injoignable", error.title === "Backend injoignable" ? "Backend hors ligne" : null);
  }
  renderHistory();
}

function setApi(ok, label) {
  $("apiDot").className = "dot " + (ok ? "ok" : "err");
  $("apiStatus").textContent = label || (ok ? "API connectée · Groq" : "API indisponible");
}

function renderHistory() {
  const list = $("history");
  const filter = $("historyFilter").value.trim().toLowerCase();
  const items = state.conversations.filter((c) => !filter || c.title.toLowerCase().includes(filter));
  $("historyCount").textContent = state.conversations.length || "";
  list.innerHTML = "";

  if (!items.length) {
    list.appendChild(el("div", "history-empty", filter ? "Aucun résultat." : "Aucune conversation pour ce projet."));
    return;
  }

  let group = null;
  for (const conv of items) {
    const g = relativeGroup(conv.updated_at);
    if (g !== group) { list.appendChild(el("div", "history-group", g)); group = g; }

    const row = el("div", "conv" + (conv.id === state.conversationId ? " active" : ""));
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.title = conv.title;
    row.appendChild(el("div", "conv-title", escapeHtml(conv.title)));
    const exchanges = Math.ceil(conv.message_count / 2);
    row.appendChild(el("div", "conv-meta", `${exchanges ? `${exchanges} échange${exchanges > 1 ? "s" : ""}` : "vide"} · ${timeOf(conv.updated_at)}`));

    const del = el("button", "conv-del", '<svg viewBox="0 0 16 16"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M5 4.5l.5 8.5h5l.5-8.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>');
    del.type = "button";
    del.setAttribute("aria-label", "Supprimer la conversation");
    del.onclick = (e) => { e.stopPropagation(); confirmDelete(del, conv); };
    row.appendChild(del);

    row.onclick = () => openConversation(conv.id);
    row.onkeydown = (e) => { if (e.key === "Enter") openConversation(conv.id); };
    list.appendChild(row);
  }
}

function confirmDelete(button, conv) {
  if (!button.classList.contains("confirm")) {
    button.classList.add("confirm");
    button.textContent = "Supprimer ?";
    setTimeout(() => { if (button.isConnected) renderHistory(); }, 3000);
    return;
  }
  api("DELETE", `/conversations/${conv.id}`)
    .then(() => {
      toast("Conversation supprimée");
      if (conv.id === state.conversationId) newConversation();
      loadHistory();
    })
    .catch((error) => toast(error.title));
}

async function openConversation(id) {
  if (state.busy) return;
  closeDrawer();
  try {
    const data = await api("GET", `/conversations/${id}`);
    state.conversationId = id;
    resetThread();
    let pendingQuestion = null;
    for (const m of data.messages) {
      if (m.role === "user") pendingQuestion = m.content;
      else {
        const turn = addTurn(pendingQuestion || "", false);
        fillTurn(turn, { answer: m.content, sources: m.sources, tools_used: m.tools_used, created_at: m.created_at });
        pendingQuestion = null;
      }
    }
    if (pendingQuestion) addTurn(pendingQuestion, false);
    setTitle(data.title);
    renderHistory();
    $("scroll").scrollTop = 0;
  } catch (error) {
    toast(error.title);
  }
}

function newConversation() {
  if (state.busy) return;
  state.conversationId = null;
  resetThread();
  setTitle(null);
  renderHistory();
  closeDrawer();
  $("question").focus();
}

/* ---------------- Fil de discussion ---------------- */

function resetThread() {
  $("thread").innerHTML = "";
  state.turns = 0;
  updateEmpty();
}

function updateEmpty() {
  $("empty").hidden = state.turns > 0;
}

function setTitle(title) {
  $("crumbTitle").textContent = title || "Nouvelle analyse";
  document.title = title ? `${title} · CodeMind` : "CodeMind AI";
}

function addTurn(question, animate = true) {
  state.turns += 1;
  updateEmpty();
  const turn = el("article", "turn");
  if (!animate) turn.style.animation = "none";
  turn.appendChild(el("div", "turn-index", String(state.turns).padStart(2, "0")));
  turn.appendChild(el("h2", "turn-q", escapeHtml(question)));
  const body = el("div", "turn-body");
  turn.appendChild(body);
  $("thread").appendChild(turn);
  return turn;
}

const PHASES = [
  ["Recherche sémantique", 0],
  ["Rerank", 2500],
  ["Dépendances", 4500],
  ["Génération Groq", 7000],
];

function showPending(turn) {
  const body = turn.querySelector(".turn-body");
  const pending = el("div", "pending");
  const steps = el("div", "steps");
  const nodes = PHASES.map(([label]) => { const s = el("span", "step", label); steps.appendChild(s); return s; });
  const elapsed = el("span", "elapsed", "0 s");
  pending.append(steps, el("div", "skeleton", "<i></i><i></i><i></i>"), elapsed);
  body.appendChild(pending);

  const start = performance.now();
  const timer = setInterval(() => {
    const ms = performance.now() - start;
    elapsed.textContent = `${Math.floor(ms / 1000)} s`;
    let current = 0;
    PHASES.forEach(([, at], i) => { if (ms >= at) current = i; });
    nodes.forEach((n, i) => n.className = "step" + (i < current ? " done" : i === current ? " on" : ""));
  }, 250);

  return () => { clearInterval(timer); pending.remove(); return performance.now() - start; };
}

function groupSources(sources) {
  const byFile = new Map();
  for (const s of sources || []) {
    if (!s || !s.file) continue;
    if (!byFile.has(s.file)) byFile.set(s.file, []);
    if (s.start_line) byFile.get(s.file).push([s.start_line, s.end_line || s.start_line]);
  }
  return [...byFile.entries()].map(([file, ranges]) => ({
    file,
    ranges: ranges.sort((a, b) => a[0] - b[0]),
  }));
}

function renderEvidence(sources, answer) {
  const files = groupSources(sources);
  const aside = el("aside", "evidence");
  const head = el("div", "evidence-head");
  head.append(el("span", "eyebrow", "Preuves"), el("span", "evidence-count", `${files.length} fichier${files.length > 1 ? "s" : ""}`));
  aside.appendChild(head);

  if (!files.length) {
    aside.appendChild(el("div", "evidence-empty", "Aucune source retournée."));
    return aside;
  }

  // Les fichiers explicitement cites dans la reponse passent en premier
  files.forEach((f) => {
    const stem = baseName(f.file).replace(/\.[^.]+$/, "");
    f.cited = new RegExp(`\\b${stem.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`).test(answer);
  });
  files.sort((a, b) => b.cited - a.cited);

  const list = el("ol", "evidence-list");
  files.forEach((f, i) => {
    const li = el("li", "ev");
    if (i >= EVIDENCE_VISIBLE) li.hidden = true;
    const dir = f.file.split(/[\\/]/).slice(0, -1).join("/");
    li.appendChild(el("div", "ev-file" + (f.cited ? " cited" : ""), escapeHtml(baseName(f.file))));
    li.title = f.cited ? "Cité dans la réponse" : "Fourni au modèle";
    li.appendChild(el("div", "ev-path", escapeHtml(dir.replace(/^src\/main\/java\//, "…/"))));
    if (f.ranges.length) {
      const lines = el("div", "ev-lines");
      f.ranges.forEach(([a, b]) => lines.appendChild(el("span", "ev-range", a === b ? `L${a}` : `L${a}–${b}`)));
      li.appendChild(lines);
    }
    list.appendChild(li);
  });
  aside.appendChild(list);

  if (files.length > EVIDENCE_VISIBLE) {
    const more = el("button", "evidence-more", `+ ${files.length - EVIDENCE_VISIBLE} autres`);
    more.type = "button";
    more.onclick = () => { list.querySelectorAll("[hidden]").forEach((n) => (n.hidden = false)); more.remove(); };
    aside.appendChild(more);
  }
  return aside;
}

function fillTurn(turn, data, elapsedMs) {
  const body = turn.querySelector(".turn-body");
  body.innerHTML = "";

  const answer = el("div", "answer", renderMarkdown(data.answer));
  enhanceCode(answer);
  body.append(answer, renderEvidence(data.sources, data.answer || ""));

  const foot = el("div", "turn-foot");
  const tools = data.tools_used || [];
  if (tools.length) {
    tools.forEach((t, i) => foot.appendChild(el("span", "chip" + (i === 0 && t === "search_code" ? " auto" : ""), escapeHtml(t))));
  }
  const meta = [];
  if (elapsedMs) meta.push(`${(elapsedMs / 1000).toFixed(1)} s`);
  if (data.created_at) meta.push(timeOf(data.created_at));
  if (meta.length) foot.appendChild(el("span", "foot-meta", meta.join(" · ")));
  foot.appendChild(el("span", "foot-spacer"));
  const copy = el("button", "ghost-btn", "Copier la réponse");
  copy.type = "button";
  copy.onclick = () => navigator.clipboard.writeText(data.answer).then(() => toast("Réponse copiée"));
  foot.appendChild(copy);
  turn.appendChild(foot);
}

function showError(turn, error, question) {
  const body = turn.querySelector(".turn-body");
  body.innerHTML = "";
  const box = el("div", "error", `<strong>${escapeHtml(error.title || "Erreur")}</strong>${escapeHtml(error.message)}`);
  const retry = el("button", "ghost-btn", "Réessayer");
  retry.type = "button";
  retry.onclick = () => { turn.remove(); state.turns -= 1; updateEmpty(); ask(question); };
  box.appendChild(el("br"));
  box.appendChild(retry);
  body.appendChild(box);
}

/* ---------------- Envoi ---------------- */

async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  state.busy = true;
  syncComposer();

  const turn = addTurn(question);
  turn.scrollIntoView({ behavior: "smooth", block: "start" });
  const stop = showPending(turn);

  try {
    const payload = { project_path: projectPath(), question };
    if (state.conversationId) payload.conversation_id = state.conversationId;
    const data = await api("POST", "/chat", payload);
    const elapsed = stop();
    const isNew = !state.conversationId;
    state.conversationId = data.conversation_id;
    fillTurn(turn, data, elapsed);
    if (isNew) setTitle(question);
    loadHistory();
  } catch (error) {
    stop();
    showError(turn, error, question);
  } finally {
    state.busy = false;
    syncComposer();
  }
}

function syncComposer() {
  const q = $("question");
  $("sendBtn").disabled = state.busy || !q.value.trim();
  q.placeholder = state.busy ? "CodeMind analyse le code…" : "Pose une question sur le code…";
}

function autoGrow() {
  const q = $("question");
  q.style.height = "auto";
  q.style.height = Math.min(q.scrollHeight, 200) + "px";
}

/* ---------------- Indexation ---------------- */

async function indexProject() {
  const btn = $("indexBtn");
  const status = $("indexStatus");
  if (btn.classList.contains("spin")) return;
  btn.classList.add("spin");
  status.className = "project-status";
  status.textContent = "Indexation… (plusieurs minutes sur CPU)";
  try {
    const data = await api("POST", "/projects/index", { project_path: projectPath() });
    status.className = "project-status ok";
    status.textContent = `${data.total_components} chunks indexés`;
  } catch (error) {
    status.className = "project-status err";
    status.textContent = error.message;
  } finally {
    btn.classList.remove("spin");
  }
}

/* ---------------- Projet ---------------- */

function syncProject() {
  const name = baseName(projectPath()) || "—";
  $("projectName").textContent = name;
  $("crumbProject").textContent = name;
  localStorage.setItem("codemind.project", projectPath());
}

/* ---------------- Tiroir mobile ---------------- */

function closeDrawer() { $("shell").classList.remove("drawer"); }

/* ---------------- Initialisation ---------------- */

function init() {
  $("projectPath").value = localStorage.getItem("codemind.project") || DEFAULT_PROJECT;
  syncProject();

  const sugg = $("suggestions");
  SUGGESTIONS.forEach(([tag, text]) => {
    const b = el("button", "suggestion");
    b.type = "button";
    b.innerHTML = `<span class="suggestion-tag">${escapeHtml(tag)}<span class="suggestion-arrow">→</span></span><span class="suggestion-text">${escapeHtml(text)}</span>`;
    b.onclick = () => ask(text);
    sugg.appendChild(b);
  });

  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("question");
    const text = q.value;
    if (!text.trim() || state.busy) return;
    q.value = "";
    autoGrow();
    ask(text);
  });
  $("question").addEventListener("input", () => { autoGrow(); syncComposer(); });
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("composer").requestSubmit();
    }
  });

  $("newBtn").onclick = newConversation;
  $("indexBtn").onclick = indexProject;
  $("historyFilter").addEventListener("input", renderHistory);
  $("projectPath").addEventListener("change", () => { syncProject(); newConversation(); loadHistory(); });
  $("menuBtn").onclick = () => $("shell").classList.add("drawer");
  $("scrim").onclick = closeDrawer;

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newConversation(); }
    if (e.key === "Escape") closeDrawer();
  });

  syncComposer();
  updateEmpty();
  loadHistory();
  $("question").focus();
}

document.addEventListener("DOMContentLoaded", init);
