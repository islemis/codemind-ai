/* CodeMind AI — interface web multi-projets (servie par frontend/app.py). */

const API = new URLSearchParams(location.search).get("api") || window.CODEMIND_API_URL || "http://localhost:8000";
const EVIDENCE_VISIBLE = 6;
const POLL_MS = 2000;

// Questions generiques : valables pour n'importe quel projet
const SUGGESTIONS = [
  ["Architecture", "Give an overview of this project's architecture and its main modules."],
  ["Points d'entrée", "What are the main entry points, and how does a request or call flow through the code?"],
  ["Données", "Which data models exist and how are they created, validated and stored?"],
  ["Sécurité", "How are authentication, authorization or input validation handled, if at all?"],
];

const $ = (id) => document.getElementById(id);
const state = {
  projects: [],
  projectId: localStorage.getItem("codemind.projectId"),
  conversationId: null,
  conversations: [],
  busy: false,
  turns: 0,
  pollTimer: null,
  inspected: null,
};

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
    const titles = {
      429: "Limite Groq atteinte", 413: "Requête trop grande", 404: "Introuvable", 400: "Requête invalide",
      401: "Authentification requise", 403: "Accès refusé", 409: "Action impossible", 503: "Service injoignable",
    };
    const detail = data.detail;
    const message = typeof detail === "string" ? detail : (detail && detail.message) || JSON.stringify(detail || data);
    throw new ApiError(titles[response.status] || `Erreur ${response.status}`, message, detail && detail.code);
  }
  return data;
}
class ApiError extends Error {
  constructor(title, detail, code) { super(detail); this.title = title; this.code = code; }
}

/* ---------------- Helpers ---------------- */

const baseName = (p) => (p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop();
const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const currentProject = () => state.projects.find((p) => p.id === state.projectId) || null;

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
  toast.timer = setTimeout(() => t.classList.remove("show"), 2200);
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

const ICONS = {
  local: '<svg viewBox="0 0 16 16"><path d="M2 4.5A1.5 1.5 0 0 1 3.5 3h3l1.5 1.5h4.5A1.5 1.5 0 0 1 14 6v5.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>',
  github: '<svg viewBox="0 0 16 16"><path fill="currentColor" d="M8 .2a8 8 0 0 0-2.5 15.6c.4 0 .5-.2.5-.4v-1.5c-2.2.5-2.7-1-2.7-1-.4-.9-.9-1.2-.9-1.2-.7-.5.1-.5.1-.5.8.1 1.2.8 1.2.8.7 1.3 1.9.9 2.3.7.1-.5.3-.9.5-1.1-1.8-.2-3.6-.9-3.6-4 0-.9.3-1.6.8-2.1-.1-.2-.4-1 .1-2.1 0 0 .7-.2 2.2.8a7.5 7.5 0 0 1 4 0c1.5-1 2.2-.8 2.2-.8.5 1.1.2 1.9.1 2.1.5.6.8 1.3.8 2.1 0 3.1-1.9 3.8-3.6 4 .3.3.6.8.6 1.5v2.2c0 .2.1.5.6.4A8 8 0 0 0 8 .2z"/></svg>',
  reindex: '<svg viewBox="0 0 20 20"><path d="M4 10a6 6 0 0 1 10.2-4.3M16 10a6 6 0 0 1-10.2 4.3M14.5 3v3h-3M5.5 17v-3h3" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  trash: '<svg viewBox="0 0 16 16"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M5 4.5l.5 8.5h5l.5-8.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};

const STATUS_LABELS = { indexed: "Indexé", registered: "Non indexé", queued: "En attente", indexing: "Indexation", failed: "Échec" };

/* ---------------- Projets ---------------- */

async function loadProjects() {
  try {
    const data = await api("GET", "/projects");
    state.projects = data.projects || [];
    setApi(true);
  } catch (error) {
    state.projects = [];
    setApi(false, error.title === "Backend injoignable" ? "Backend hors ligne" : null);
  }
  if (!currentProject() && state.projects.length) {
    selectProject((state.projects.find((p) => p.chat_ready) || state.projects[0]).id, { silent: true });
  }
  renderProjects();
  renderProjectHeader();
  schedulePolling();
}

function setApi(ok, label) {
  $("apiDot").className = "dot " + (ok ? "ok" : "err");
  $("apiStatus").textContent = label || (ok ? "API connectée · Groq" : "API indisponible");
}

function projectMeta(p) {
  if (p.status === "queued" || p.status === "indexing") {
    return (p.progress && p.progress.label) || p.status_message || STATUS_LABELS[p.status];
  }
  const parts = [];
  if (p.chunk_count) parts.push(`${p.chunk_count} chunks`);
  if (p.source_type === "github") parts.push(`${p.branch}${p.indexed_commit ? "@" + p.indexed_commit.slice(0, 7) : ""}`);
  return parts.join(" · ");
}

function renderProjects() {
  const list = $("projectList");
  list.innerHTML = "";
  if (!state.projects.length) {
    list.appendChild(el("div", "proj-empty", "Aucun projet. Ajoute un dossier local ou un dépôt GitHub."));
    return;
  }
  for (const p of state.projects) {
    const row = el("div", "proj" + (p.id === state.projectId ? " active" : ""));
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.title = p.source_type === "github" ? `${p.github_url} (${p.visibility})` : p.local_path || p.name;
    row.appendChild(el("span", "proj-icon", ICONS[p.source_type]));
    row.appendChild(el("div", "proj-name", escapeHtml(p.name)));

    const meta = el("div", "proj-meta");
    meta.append(el("span", `pill ${p.status}`, STATUS_LABELS[p.status] || p.status), el("span", "", escapeHtml(projectMeta(p))));
    row.appendChild(meta);

    const actions = el("div", "proj-actions");
    const re = el("button", "proj-act", ICONS.reindex);
    re.type = "button";
    re.title = p.source_type === "github" ? "Récupérer le dernier commit et réindexer" : "Réindexer";
    re.setAttribute("aria-label", re.title);
    re.disabled = p.status === "queued" || p.status === "indexing";
    re.onclick = (e) => { e.stopPropagation(); reindexProject(p); };
    const del = el("button", "proj-act danger", ICONS.trash);
    del.type = "button";
    del.title = "Retirer le projet (index et conversations)";
    del.setAttribute("aria-label", del.title);
    del.onclick = (e) => { e.stopPropagation(); confirmRemoveProject(del, actions, p); };
    actions.append(re, del);
    row.appendChild(actions);

    row.onclick = () => selectProject(p.id);
    row.onkeydown = (e) => { if (e.key === "Enter") selectProject(p.id); };
    list.appendChild(row);
  }
}

function selectProject(id, { silent = false } = {}) {
  if (state.busy && !silent) return toast("Attends la fin de la réponse en cours");
  const changed = id !== state.projectId;
  state.projectId = id;
  localStorage.setItem("codemind.projectId", id);
  if (changed || silent) {
    // Jamais la conversation d'un autre projet
    state.conversationId = null;
    resetThread();
    setTitle(null);
  }
  renderProjects();
  renderProjectHeader();
  loadHistory();
  closeDrawer();
}

function renderProjectHeader() {
  const p = currentProject();
  $("crumbProject").textContent = p ? p.name : "Aucun projet";
  const meta = [];
  if (p) {
    meta.push(p.source_type === "github" ? `GitHub · ${p.visibility === "private" ? "privé" : "public"} · ${p.branch}` : "Local");
    if (p.indexed_commit) meta.push(p.indexed_commit.slice(0, 7));
    if (p.file_count) meta.push(`${p.file_count} fichiers`);
  }
  $("topMeta").textContent = meta.join(" · ");

  const notice = $("projectNotice");
  notice.className = "notice";
  notice.innerHTML = "";
  let show = true;
  if (!p) {
    notice.innerHTML = `<span class="grow"><strong>Aucun projet sélectionné.</strong> Ajoute un dossier local ou un dépôt GitHub pour commencer.</span>`;
    const b = el("button", "btn btn-primary", "Ajouter un projet");
    b.onclick = openAddModal;
    notice.appendChild(b);
  } else if (p.status === "queued" || p.status === "indexing") {
    notice.classList.add("warn");
    const step = (p.progress && p.progress.label) || p.status_message || "Indexation";
    notice.innerHTML = `<span class="grow"><strong>Indexation en cours</strong> — ${escapeHtml(step)}${p.progress && p.progress.count ? ` (${p.progress.count} chunks)` : ""}.
      ${p.chat_ready ? "Les réponses utilisent l'index précédent en attendant." : "Le chat sera disponible à la fin."}</span>`;
  } else if (!p.chat_ready) {
    notice.classList.add(p.status === "failed" ? "err" : "warn");
    notice.innerHTML = `<span class="grow"><strong>Ce projet n'est pas encore indexé.</strong> ${escapeHtml(p.status === "failed" ? p.status_message || "" : "Indexe-le pour pouvoir poser des questions.")}</span>`;
    const b = el("button", "btn btn-primary", "Indexer");
    b.onclick = () => reindexProject(p);
    notice.appendChild(b);
  } else if (p.status_message && p.status_message.startsWith("Indexing failed")) {
    notice.classList.add("err");
    notice.innerHTML = `<span class="grow">${escapeHtml(p.status_message)}</span>`;
  } else {
    show = false;
  }
  notice.hidden = !show;
  syncComposer();
}

async function reindexProject(p) {
  try {
    await api("POST", `/projects/${p.id}/reindex`, { update_source: true });
    toast(`Indexation de ${p.name} lancée`);
    await loadProjects();
  } catch (error) {
    toast(error.message);
  }
}

function confirmRemoveProject(button, actions, p) {
  if (!button.classList.contains("confirm")) {
    button.classList.add("confirm");
    actions.classList.add("show");
    button.textContent = "Retirer ?";
    setTimeout(() => { if (button.isConnected) renderProjects(); }, 3500);
    return;
  }
  // Confirmation explicite exigee par l'API : le nom du projet
  api("DELETE", `/projects/${p.id}?confirm=${encodeURIComponent(p.name)}`)
    .then((r) => {
      toast(`${p.name} retiré (${r.chunks_removed} chunks supprimés)`);
      if (p.id === state.projectId) { state.projectId = null; localStorage.removeItem("codemind.projectId"); }
      loadProjects();
    })
    .catch((error) => { toast(error.message); renderProjects(); });
}

function schedulePolling() {
  clearTimeout(state.pollTimer);
  const running = state.projects.some((p) => p.status === "queued" || p.status === "indexing");
  if (!running) return;
  state.pollTimer = setTimeout(async () => {
    const before = currentProject();
    await loadProjects();
    const after = currentProject();
    if (before && after && before.status !== after.status && after.status === "indexed") {
      toast(`${after.name} est indexé (${after.chunk_count} chunks)`);
    }
  }, POLL_MS);
}

/* ---------------- Ajouter un projet ---------------- */

function openAddModal() {
  $("addModal").hidden = false;
  switchTab("github");
  setTimeout(() => $("ghUrl").focus(), 50);
}
function closeAddModal() { $("addModal").hidden = true; }

function switchTab(tab) {
  $("tabGithub").classList.toggle("active", tab === "github");
  $("tabLocal").classList.toggle("active", tab === "local");
  $("paneGithub").hidden = tab !== "github";
  $("paneLocal").hidden = tab !== "local";
}

function setMsg(id, text, kind) {
  const m = $(id);
  m.textContent = text || "";
  m.className = "form-msg" + (kind ? " " + kind : "");
}

function setBusy(button, busy) {
  button.disabled = busy;
  button.classList.toggle("busy", busy);
}

async function inspectRepository(e) {
  if (e) e.preventDefault();
  const url = $("ghUrl").value.trim();
  if (!url) return;
  const btn = $("ghCheckBtn");
  setBusy(btn, true);
  setMsg("ghMsg", "Vérification du dépôt…");
  $("ghResult").hidden = $("ghAuth").hidden = $("ghImport").hidden = true;
  try {
    const info = await api("GET", `/github/inspect?url=${encodeURIComponent(url)}`);
    state.inspected = info;
    renderInspection(info);
    setMsg("ghMsg", "");
  } catch (error) {
    state.inspected = null;
    setMsg("ghMsg", error.message, "err");
  } finally {
    setBusy(btn, false);
  }
}

function renderInspection(info) {
  const card = $("ghResult");
  const badge = info.accessible
    ? (info.visibility === "public" ? '<span class="repo-badge public">Public</span>' : '<span class="repo-badge private">Privé · accès OK</span>')
    : '<span class="repo-badge locked">Privé ou introuvable</span>';
  card.innerHTML = `<div class="repo-title">${badge}<span>${escapeHtml(info.owner)}/${escapeHtml(info.repo)}</span></div>
    <div class="repo-msg">${escapeHtml(info.message)}</div>`;
  if (info.already_imported && info.already_imported.length) {
    card.appendChild(el("div", "repo-msg", `Déjà importé : ${info.already_imported.map((p) => `${escapeHtml(p.name)} (${escapeHtml(p.branch)})`).join(", ")}`));
  }
  card.hidden = false;

  if (!info.accessible) {
    renderAuthHelp(info);
    return;
  }
  const select = $("ghBranch");
  select.innerHTML = "";
  for (const b of info.branches) {
    const o = el("option", "", escapeHtml(b + (b === info.default_branch ? "  (par défaut)" : "")));
    o.value = b;
    if (b === (info.branch_hint || info.default_branch)) o.selected = true;
    select.appendChild(o);
  }
  $("ghImport").hidden = false;
}

async function renderAuthHelp(info) {
  const box = $("ghAuth");
  box.hidden = false;
  box.innerHTML = "<div>Chargement des comptes GitHub…</div>";
  let auth = { providers: [], connect: {} };
  try { auth = await api("GET", "/github/auth"); } catch { /* ignore */ }
  const gcm = auth.providers.find((p) => p.name === "gcm") || {};
  const gh = auth.providers.find((p) => p.name === "gh") || {};
  const accounts = (gcm.accounts || []).join(", ");
  box.innerHTML = `
    <div><strong>Ce dépôt nécessite une authentification</strong> (ou il n'existe pas).
      ${accounts ? `Compte connecté via Git Credential Manager : <strong>${escapeHtml(accounts)}</strong> — il n'a pas accès à ce dépôt.` : "Aucun compte GitHub n'est connecté sur ce poste."}</div>
    <div>Permissions minimales recommandées : jeton <em>fine-grained</em> avec <strong>Contents : Read-only</strong>, limité à ce dépôt. CodeMind ne voit jamais le jeton : il reste dans le gestionnaire d'identifiants Windows.</div>
    <div class="row"></div>`;
  const row = box.querySelector(".row");
  if (gcm.available) {
    const connect = el("button", "btn", accounts ? "Connecter un autre compte" : "Connecter GitHub");
    connect.type = "button";
    connect.onclick = () => connectGithub(connect);
    row.appendChild(connect);
  } else if (!gh.available) {
    row.appendChild(el("span", "", "Installe Git for Windows (Git Credential Manager) ou GitHub CLI puis lance <code>gh auth login</code>."));
  }
  const again = el("button", "btn", "Vérifier à nouveau");
  again.type = "button";
  again.onclick = () => inspectRepository();
  row.appendChild(again);
}

async function connectGithub(button) {
  setBusy(button, true);
  setMsg("ghMsg", "Termine la connexion dans la fenêtre Git Credential Manager…");
  try {
    let status = await api("POST", "/github/connect");
    while (status.state === "running") {
      await new Promise((r) => setTimeout(r, 2000));
      status = (await api("GET", "/github/auth")).connect;
    }
    if (status.state === "connected") {
      setMsg("ghMsg", "Compte GitHub connecté. Nouvelle vérification…", "ok");
      await inspectRepository();
    } else {
      setMsg("ghMsg", status.message || "Connexion annulée.", "err");
    }
  } catch (error) {
    setMsg("ghMsg", error.message, "err");
  } finally {
    if (button.isConnected) setBusy(button, false);
  }
}

async function importRepository() {
  const info = state.inspected;
  if (!info) return;
  const btn = $("ghImportBtn");
  setBusy(btn, true);
  setMsg("ghMsg", "Clonage du dépôt (lecture seule, aucun script exécuté)…");
  try {
    const data = await api("POST", "/projects/github", {
      url: info.url, branch: $("ghBranch").value, name: $("ghName").value.trim() || null, index: true,
    });
    toast(data.created ? `${data.project.name} importé — indexation lancée` : `${data.project.name} était déjà importé`);
    closeAddModal();
    $("ghUrl").value = $("ghName").value = "";
    state.inspected = null;
    $("ghResult").hidden = $("ghAuth").hidden = $("ghImport").hidden = true;
    setMsg("ghMsg", "");
    await loadProjects();
    selectProject(data.project.id);
  } catch (error) {
    setMsg("ghMsg", error.message, "err");
  } finally {
    setBusy(btn, false);
  }
}

async function addLocalProject(e) {
  e.preventDefault();
  const path = $("localPath").value.trim();
  if (!path) return;
  const btn = $("localAddBtn");
  setBusy(btn, true);
  setMsg("localMsg", "Vérification du dossier…");
  try {
    const data = await api("POST", "/projects/local", {
      path, name: $("localName").value.trim() || null, index: $("localIndex").checked,
    });
    toast(data.created ? `${data.project.name} ajouté` : `${data.project.name} était déjà enregistré`);
    closeAddModal();
    $("localPath").value = $("localName").value = "";
    setMsg("localMsg", "");
    await loadProjects();
    selectProject(data.project.id);
  } catch (error) {
    setMsg("localMsg", error.message, "err");
  } finally {
    setBusy(btn, false);
  }
}

/* ---------------- Historique (par projet) ---------------- */

async function loadHistory() {
  if (!state.projectId) { state.conversations = []; renderHistory(); return; }
  const requested = state.projectId;
  try {
    const data = await api("GET", `/conversations?project_id=${encodeURIComponent(requested)}`);
    if (requested !== state.projectId) return;   // projet change entre-temps
    state.conversations = data.conversations || [];
  } catch {
    state.conversations = [];
  }
  renderHistory();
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

    const del = el("button", "conv-del", ICONS.trash);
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
    if (!byFile.has(s.file)) byFile.set(s.file, { ranges: [], kinds: new Set(), dependencyOf: new Set() });
    const entry = byFile.get(s.file);
    if (s.start_line) entry.ranges.push([s.start_line, s.end_line || s.start_line]);
    entry.kinds.add(s.retrieval || "search");
    if (s.dependency_of) entry.dependencyOf.add(baseName(s.dependency_of));
  }
  return [...byFile.entries()].map(([file, e]) => ({
    file,
    ranges: e.ranges.sort((a, b) => a[0] - b[0]),
    // "search" l'emporte : le fichier a ete trouve par la recherche elle-meme
    kind: e.kinds.has("search") ? "search" : e.kinds.has("dependency") ? "dependency" : "file",
    dependencyOf: [...e.dependencyOf],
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
    const tag = f.kind === "dependency" ? '<span class="ev-tag dependency">dép.</span>'
      : f.kind === "file" ? '<span class="ev-tag file">lu</span>' : "";
    li.appendChild(el("div", "ev-file" + (f.cited ? " cited" : ""), escapeHtml(baseName(f.file)) + tag));
    li.title = (f.cited ? "Cité dans la réponse. " : "Fourni au modèle. ")
      + (f.kind === "dependency" ? `Ajouté par expansion de dépendances (utilisé par ${f.dependencyOf.join(", ") || "un résultat"}).`
        : f.kind === "file" ? "Lu en entier par l'agent (read_project_file)." : "Trouvé par la recherche (Jina + rerank).");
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
  if (files.some((f) => f.kind !== "search")) {
    aside.appendChild(el("div", "evidence-legend", "<span class=\"ev-tag dependency\">dép.</span> expansion de dépendances · <span class=\"ev-tag file\">lu</span> fichier lu par l'agent"));
  }
  return aside;
}

function fillTurn(turn, data, elapsedMs) {
  const body = turn.querySelector(".turn-body");
  body.innerHTML = "";

  const answer = el("div", "answer", renderMarkdown(data.answer));
  enhanceCode(answer);
  body.appendChild(answer);
  // Question hors du projet : pas de preuves a afficher
  if ((data.sources || []).length) body.appendChild(renderEvidence(data.sources, data.answer || ""));
  else body.classList.add("no-evidence");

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
  const project = currentProject();
  if (!question || state.busy) return;
  if (!project || !project.chat_ready) return toast("Sélectionne un projet indexé");
  state.busy = true;
  syncComposer();

  const projectId = project.id;
  const turn = addTurn(question);
  turn.scrollIntoView({ behavior: "smooth", block: "start" });
  const stop = showPending(turn);

  try {
    const payload = { project_id: projectId, question };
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
  const project = currentProject();
  const ready = !!(project && project.chat_ready);
  q.disabled = !ready;
  $("sendBtn").disabled = state.busy || !ready || !q.value.trim();
  q.placeholder = !project ? "Ajoute ou sélectionne un projet…"
    : !ready ? "Indexe ce projet pour poser des questions…"
    : state.busy ? "CodeMind analyse le code…"
    : `Pose une question sur ${project.name}…`;
  document.querySelectorAll(".suggestion").forEach((b) => (b.disabled = !ready));
}

function autoGrow() {
  const q = $("question");
  q.style.height = "auto";
  q.style.height = Math.min(q.scrollHeight, 200) + "px";
}

/* ---------------- Tiroir mobile ---------------- */

function closeDrawer() { $("shell").classList.remove("drawer"); }

/* ---------------- Initialisation ---------------- */

function init() {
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
  $("historyFilter").addEventListener("input", renderHistory);
  $("menuBtn").onclick = () => $("shell").classList.add("drawer");
  $("scrim").onclick = closeDrawer;

  // Ajouter un projet
  $("addProjectBtn").onclick = openAddModal;
  $("closeAddBtn").onclick = closeAddModal;
  $("addModal").addEventListener("mousedown", (e) => { if (e.target === $("addModal")) closeAddModal(); });
  $("tabGithub").onclick = () => switchTab("github");
  $("tabLocal").onclick = () => switchTab("local");
  $("paneGithub").addEventListener("submit", inspectRepository);
  $("ghImportBtn").onclick = importRepository;
  $("paneLocal").addEventListener("submit", addLocalProject);

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newConversation(); }
    if (e.key === "Escape") { closeDrawer(); closeAddModal(); }
  });

  syncComposer();
  updateEmpty();
  loadProjects();
}

document.addEventListener("DOMContentLoaded", init);
