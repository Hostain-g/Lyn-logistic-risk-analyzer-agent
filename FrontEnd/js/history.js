'use strict';

const storagePrefix = 'civic-works.frontend.message.';
const deletedChatPrefix = 'civic-works.frontend.deleted.';
const chatTitlePrefix = 'civic-works.frontend.title.';
const messages = new Map();
const chatTitles = new Map();
const drafts = new Map();
const draftAttachments = new Map();
const sourceSelections = new Map();
const deletedChats = new Set();
let currentChat = null;
let chatToDelete = null;
let chatToRename = null;
let savingAttachments = false;
let activeReply = null;
let attachmentDatabase;
let activeReview = null;
let activeReportScope = {};
let statusRequest = 0;
let browserSession;
let sourceCatalog = [];
let sourceGroups = [];
let sourceLabels = new Map();
let pendingNamedFile = null;

const historyList = document.getElementById('history-list');
const historyEmpty = document.getElementById('history-empty');
const historySearch = document.getElementById('history-search');
const historyNoMatches = document.getElementById('history-no-matches');
const historyItem = document.getElementById('history-item');
const canvas = document.getElementById('canvas');
const chatScroll = document.getElementById('chat-scroll');
const welcome = document.getElementById('welcome');
const conversation = document.getElementById('conversation');
const conversationTitle = document.getElementById('conversation-title');
const messageList = document.getElementById('messages');
const connectionStatus = document.getElementById('connection-status');
const backendMode = document.getElementById('backend-mode');
const reviewPanel = document.getElementById('review-panel');
const reviewMeta = document.getElementById('review-meta');
const reviewFiles = document.getElementById('review-files');
const reviewDialogFiles = document.getElementById('risk-review-files');
const reviewDialog = document.getElementById('risk-review-dialog');
const openReview = document.getElementById('open-review');
const reviewForm = document.getElementById('review-form');
const reviewItems = document.getElementById('review-items');
const reviewStatus = document.getElementById('review-status');
const finishReview = document.getElementById('finish-review');
const reportsPanel = document.getElementById('reports-panel');
const reportsMeta = document.getElementById('reports-meta');
const reportLinks = document.getElementById('report-links');
const downloadTemplate = document.getElementById('report-download');
const draftForm = document.getElementById('draft-form');
const sourcePickerRow = document.getElementById('source-picker-row');
const sourceToggle = document.getElementById('source-toggle');
const sourceCurrent = document.getElementById('source-current');
const sourceMenu = document.getElementById('source-menu');
const sourceSearch = document.getElementById('source-search');
const sourceOptions = document.getElementById('source-options');
const sourceNoMatches = document.getElementById('source-no-matches');
const question = document.getElementById('question');
const submitButton = document.getElementById('submit-message');
const stopReplyButton = document.getElementById('stop-reply');
const attachButton = document.getElementById('attach-files');
const draftFileList = document.getElementById('draft-files');
const filePicker = document.getElementById('file-picker');
const attachmentNotice = document.getElementById('attachment-notice');
const attachmentDialog = document.getElementById('attachment-dialog');
const attachmentSources = document.getElementById('attachment-sources');
const computerButton = document.getElementById('browse-computer');
const cloudSource = document.getElementById('cloud-source');
const cloudInstructions = document.getElementById('cloud-instructions');
const cloudLink = document.getElementById('cloud-link');
const cloudBrowse = document.getElementById('browse-cloud');
const backToSources = document.getElementById('back-to-sources');
const storageNotice = document.getElementById('storage-notice');
const newChatButton = document.getElementById('new-chat');
const deleteDialog = document.getElementById('delete-dialog');
const deleteDescription = document.getElementById('delete-description');
const deleteError = document.getElementById('delete-error');
const renameDialog = document.getElementById('rename-dialog');
const renameInput = document.getElementById('rename-input');
const renameError = document.getElementById('rename-error');

const cloudProviders = {
  onedrive: { name: 'OneDrive', url: 'https://onedrive.live.com/' },
  google: { name: 'Google Drive', url: 'https://drive.google.com/drive/my-drive' },
};

function openAttachmentDatabase() {
  if (!attachmentDatabase) {
    attachmentDatabase = new Promise((resolve, reject) => {
      const request = indexedDB.open('civic-works.frontend.attachments', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('files');
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    }).catch((error) => {
      attachmentDatabase = undefined;
      throw error;
    });
  }
  return attachmentDatabase;
}

async function accessAttachments(mode, operation) {
  const database = await openAttachmentDatabase();
  return new Promise((resolve, reject) => {
    const transaction = database.transaction('files', mode);
    const request = operation(transaction.objectStore('files'));
    transaction.oncomplete = () => resolve(request.result);
    transaction.onabort = () => reject(transaction.error);
  });
}

function discardAttachments(key) {
  accessAttachments('readwrite', (store) => store.delete(key)).catch(() => {
    // Browser storage can be unavailable when a message is deleted.
  });
}

function readStoredMessage(key, value) {
  try {
    const message = JSON.parse(value);
    if (typeof message?.chatId === 'string' && typeof message.text === 'string' && Number.isFinite(message.savedAt)) {
      const attachments = Array.isArray(message.attachments) && message.attachments.every((name) => typeof name === 'string')
        ? message.attachments
        : [];
      messages.set(key, { ...message, key, attachments, stored: true });
    }
  } catch {
    // A malformed storage entry should not prevent the remaining chats from opening.
  }
}

function clearDeletedMessages() {
  for (const [key, message] of messages) {
    if (!deletedChats.has(message.chatId)) continue;
    messages.delete(key);
    if (message.attachments.length) discardAttachments(key);
    if (!message.stored) continue;
    try {
      localStorage.removeItem(key);
    } catch {
      // The deletion marker keeps the chat hidden until storage cleanup can run again.
    }
  }
}

try {
  for (let index = 0; index < localStorage.length; index += 1) {
    const key = localStorage.key(index);
    if (key?.startsWith(storagePrefix)) readStoredMessage(key, localStorage.getItem(key));
    if (key?.startsWith(deletedChatPrefix)) deletedChats.add(key.slice(deletedChatPrefix.length));
    if (key?.startsWith(chatTitlePrefix)) chatTitles.set(key.slice(chatTitlePrefix.length), localStorage.getItem(key));
  }
} catch {
  storageNotice.hidden = false;
}
clearDeletedMessages();

function chatTitle(message) {
  const savedTitle = chatTitles.get(message.chatId);
  if (savedTitle) return savedTitle;
  const title = message.text || message.attachments[0] || 'New chat';
  const characters = [...title.replace(/\s+/g, ' ')];
  return characters.length > 64 ? `${characters.slice(0, 64).join('')}…` : characters.join('');
}

function renderMessage(message) {
  const item = document.createElement('li');
  item.className = 'saved-message';
  item.textContent = message.text;
  if (!message.attachments.length) return item;

  const list = document.createElement('ul');
  list.className = 'saved-files';
  list.setAttribute('aria-label', 'Saved attachments');
  message.attachments.forEach((name, index) => {
    const fileItem = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'file-download';
    button.textContent = name;
    button.setAttribute('aria-label', `Download ${name}`);
    button.addEventListener('click', async () => {
      try {
        const storedFiles = await accessAttachments('readonly', (store) => store.get(message.key));
        const file = storedFiles?.[index];
        if (!file) {
          attachmentNotice.textContent = 'This attachment is no longer available in this browser.';
          return;
        }
        const url = URL.createObjectURL(file);
        const download = document.createElement('a');
        download.href = url;
        download.download = name;
        download.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch {
        attachmentNotice.textContent = 'This attachment couldn’t be opened.';
      }
    });
    fileItem.append(button);
    list.append(fileItem);
  });
  item.append(list);
  return item;
}

const pdfCitation = /^(.+?\.pdf)(?:\s+p\.(\S+))?$/i;
const reportReadyScope = /^(?:Whole chat|Latest upload|Selected files) · \d+ PDFs?\. (?=The PDF and Excel reports are ready to download below\.$)/;
const evidenceModeNotice = /^\*\*Evidence-only mode\*\* \(no LLM key set, so I can show what I found but not write a reasoned answer\)\.\s*/;

function reportScopeParams({ scope, snapshot, batch }) {
  if (snapshot && (scope === 'selected' || scope === 'whole')) return { scope, snapshot };
  return batch ? { batch } : {};
}

function fileReference(filename, location, label = filename, page) {
  const reference = document.createElement(location ? 'a' : 'span');
  reference.className = 'file-reference';
  reference.textContent = label;
  if (location) {
    const path = chatPath('/sources/pdf', location.chatId, { ...location.params, name: filename });
    reference.href = /^\d+$/.test(page) ? `${path}#page=${page}` : path;
    reference.target = '_blank';
    reference.rel = 'noopener';
  }
  return reference;
}

function renderFileReferences(files, location) {
  const list = document.createElement('ul');
  list.className = 'file-reference-list';
  for (const filename of files) {
    const entry = document.createElement('li');
    entry.append(fileReference(filename, location));
    list.append(entry);
  }
  return list;
}

function renderFileScope(scope, files, { citedOnly = false, location = null } = {}) {
  if (!scope && !files.length) return null;

  const knownScope = scope === 'Selected files' ? '' : scope;
  const filenames = !files.length && knownScope.toLowerCase().endsWith('.pdf') ? [knownScope] : files;
  const details = document.createElement('details');
  details.className = 'answer-files';
  const summary = document.createElement('summary');
  const badge = document.createElement('strong');
  badge.className = 'answer-scope';
  const label = knownScope ? `${knownScope} · ` : '';
  if (!filenames.length) {
    badge.textContent = knownScope || 'PDF references';
  } else if (filenames.length === 1 && !citedOnly && knownScope !== 'Whole chat') {
    badge.textContent = filenames[0];
  } else {
    badge.textContent = `${label}${filenames.length}${citedOnly ? ' cited' : ''} ${filenames.length === 1 ? 'PDF' : 'PDFs'}`;
  }
  const toggle = document.createElement('span');
  toggle.className = 'answer-files-toggle';
  toggle.textContent = 'View files';
  summary.append(badge, ' ', toggle);
  details.append(summary);
  if (filenames.length) {
    details.append(renderFileReferences(filenames, location));
  } else {
    const note = document.createElement('p');
    note.textContent = 'File list unavailable for this saved reply.';
    details.append(note);
  }
  return details;
}

function replyFileLocation(message) {
  const params = reportScopeParams({
    scope: message.answerScope, snapshot: message.answerSnapshot, batch: message.answerBatch,
  });
  return Object.keys(params).length ? { chatId: message.chatId, params } : null;
}

function renderAnswerFiles(message) {
  const scope = typeof message.answerSource === 'string' ? message.answerSource : '';
  let files = Array.isArray(message.answerFiles)
    ? message.answerFiles.filter((file) => typeof file === 'string' && file)
    : [];
  let citedOnly = false;
  if (!files.length && !scope.toLowerCase().endsWith('.pdf') && Array.isArray(message.sources)) {
    files = [...new Set(message.sources.map((source) =>
      typeof source === 'string' && source.match(pdfCitation)?.[1]).filter(Boolean))];
    citedOnly = files.length > 0;
  }
  return renderFileScope(scope, files, { citedOnly, location: replyFileLocation(message) });
}

function renderAnswer(message) {
  const item = document.createElement('li');
  item.className = 'engine-message';
  item.dataset.answerKey = message.key;
  const label = document.createElement('strong');
  label.textContent = 'Risk analyzer';
  const source = renderAnswerFiles(message);
  let text = message.answer.replace(evidenceModeNotice, '');
  if (source?.querySelector('.file-reference-list')) text = text.replace(reportReadyScope, '');
  const answer = document.createElement('p');
  // Render the model's reply as text so its contents cannot inject HTML into the page.
  answer.textContent = text.replace(/\*\*([^*\n]+)\*\*/g, '$1');
  item.append(label);
  const fileScope = document.createElement('div');
  fileScope.className = 'answer-file-scope';
  if (source) fileScope.append(source);
  item.append('\n', fileScope, answer);
  if (message.sources?.length) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'Source pages';
    const list = document.createElement('ul');
    const location = replyFileLocation(message);
    for (const source of new Set(message.sources)) {
      const entry = document.createElement('li');
      const citation = typeof source === 'string' && source.match(pdfCitation);
      if (citation) entry.append(fileReference(citation[1], location, source, citation[2]));
      else entry.textContent = source;
      list.append(entry);
    }
    details.append(summary, list);
    item.append(details);
  }
  return item;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The backend could not complete the request.');
  return data;
}

function startBrowserSession() {
  browserSession ??= api('/api/status').catch((error) => {
    browserSession = undefined;
    throw error;
  });
  return browserSession;
}

function postJson(path, data, { signal } = {}) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    signal,
  });
}

function chatPath(path, chatId, params = {}) {
  const query = new URLSearchParams(params);
  if (chatId) query.set('chat', chatId);
  return query.size ? `${path}?${query}` : path;
}

function sourceLabel(data) {
  if (data.scope === 'whole') return 'Whole chat';
  if (data.scope !== 'selected') return 'Latest upload';
  if (data.fileNames?.length === 1) return data.fileNames[0];
  const names = new Set(data.fileNames ?? []);
  const uploads = (data.catalog ?? sourceCatalog).filter((upload) =>
    upload.files.length === names.size && upload.files.every((file) => names.has(file.name)));
  return uploads.length === 1 ? `Upload ${uploads[0].number}` : 'Selected files';
}

function persistReply(message) {
  if (!message.stored || localStorage.getItem(deletedChatPrefix + message.chatId) !== null) return;
  const { key, stored, ...saved } = message;
  localStorage.setItem(key, JSON.stringify(saved));
}

async function restoreAnswerFiles(chatId, catalog) {
  const batches = new Map(catalog.map((upload) => [upload.id, upload.files.map((file) => file.name)]));
  const snapshots = new Map();
  const restored = new Map();
  const olderReplies = [...messages.values()].filter((message) =>
    message.chatId === chatId && message.answer && !message.answerFiles?.length);

  await Promise.all(olderReplies.map(async (message) => {
    let files = batches.get(`upload:${message.answerBatch}`);
    let label = message.answerSource;
    const { answerScope: scope, answerSnapshot: snapshot } = message;
    if (snapshot && (scope === 'selected' || scope === 'whole')) {
      const path = chatPath('/api/status', chatId, { scope, snapshot });
      if (!snapshots.has(path)) snapshots.set(path, api(path).catch(() => null));
      const state = await snapshots.get(path);
      if (state?.snapshot !== snapshot || state.scope !== scope) return;
      files = state.fileNames;
      label = sourceLabel({ ...state, catalog });
    }
    if (!files?.length || deletedChats.has(chatId) || messages.get(message.key) !== message) return;
    message.answerFiles = files;
    message.answerSource = label || 'Latest upload';
    restored.set(message.key, message);
    try {
      persistReply(message);
    } catch {
      storageNotice.hidden = false;
    }
  }));

  if (currentChat !== chatId || !restored.size) return;
  for (const item of messageList.children) {
    const message = restored.get(item.dataset.answerKey);
    if (message) item.querySelector('.answer-file-scope').replaceChildren(renderAnswerFiles(message));
  }
}

function searchTerms(value) {
  return value.trim().toLowerCase().split(/\s+/).filter(Boolean);
}

function renderSourceOptions() {
  const query = sourceSearch.value;
  const uploadNumber = query.match(/\bupload\s+#?\s*(\d+)\b/i);
  const terms = searchTerms(uploadNumber ? query.replace(uploadNumber[0], '') : query);
  const chosen = sourceSelections.get(currentChat) ?? 'latest';
  const groups = [];
  for (const { label, choices } of sourceGroups) {
    if (uploadNumber && label !== `Upload ${Number(uploadNumber[1])}`) continue;
    const matches = choices.filter((choice) => {
      const text = `${label} ${choice.label} ${choice.search ?? ''}`.toLowerCase();
      return terms.every((term) => /^\d+$/.test(term)
        ? text.split(/\D+/).includes(term)
        : text.includes(term));
    });
    if (!matches.length) continue;

    const group = document.createElement('div');
    group.className = 'source-group';
    if (label) {
      const heading = document.createElement('div');
      heading.className = 'source-group-label';
      heading.textContent = label;
      group.append(heading);
    }
    for (const choice of matches) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'source-option';
      button.dataset.source = choice.id;
      button.setAttribute('aria-pressed', String(choice.id === chosen));
      button.textContent = choice.label;
      group.append(button);
    }
    groups.push(group);
  }
  sourceOptions.replaceChildren(...groups);
  sourceOptions.scrollTop = 0;
  sourceNoMatches.hidden = groups.length > 0;
}

function showSourceMenu(open) {
  sourceMenu.hidden = !open;
  sourceToggle.setAttribute('aria-expanded', String(open));
  if (!open) return;
  sourceSearch.value = '';
  renderSourceOptions();
  sourceSearch.focus({ preventScroll: true });
}

function namedFileInQuestion(value) {
  const text = value.toLowerCase();
  if (/\b(?:whole|entire|full)\s+(?:chat|conversation|thread)\b|\ball\s+uploads\b/.test(text)) return null;

  const matches = sourceCatalog.flatMap((upload) => upload.files).filter((file) => {
    const name = file.name.toLowerCase();
    const stem = name.replace(/\.pdf$/, '');
    return (stem.length >= 12 ? [name, stem] : [name]).some((label) => {
      let start = text.indexOf(label);
      while (start !== -1) {
        const before = text[start - 1] ?? '';
        const after = text[start + label.length] ?? '';
        if (!/[\p{L}\p{N}_.-]/u.test(before) && !/[\p{L}\p{N}_-]/u.test(after)) return true;
        start = text.indexOf(label, start + label.length);
      }
      return false;
    });
  });
  return matches.length === 1 ? matches[0] : null;
}

function updateSourceIndicator() {
  const preview = pendingNamedFile?.chatId === currentChat ? pendingNamedFile.file : namedFileInQuestion(question.value);
  const name = preview?.name ?? sourceLabels.get(sourceSelections.get(currentChat)) ?? 'Latest upload';
  if (sourceCurrent.textContent !== name) sourceCurrent.textContent = name;
}

function renderSourcePicker(catalog) {
  sourceCatalog = catalog;
  sourceGroups = [{ label: '', choices: [
    { id: 'latest', label: 'Latest upload' },
    { id: 'whole', label: 'Whole chat' },
  ] }];
  sourceLabels = new Map([['latest', 'Latest upload'], ['whole', 'Whole chat']]);
  let fileNumber = 0;
  for (const upload of catalog) {
    const label = `Upload ${upload.number}`;
    const choices = [];
    if (upload.files.length > 1) {
      choices.push({ id: upload.id, label: `All ${upload.files.length} PDFs in ${label}` });
      sourceLabels.set(upload.id, label);
    }
    for (const file of upload.files) {
      fileNumber += 1;
      choices.push({ id: file.id, label: file.name, search: `file ${fileNumber} pdf ${fileNumber}` });
      sourceLabels.set(file.id, file.name);
    }
    sourceGroups.push({ label, choices });
  }
  const chosen = sourceSelections.get(currentChat);
  if (chosen && catalog.length && !sourceLabels.has(chosen)) sourceSelections.delete(currentChat);
  updateSourceIndicator();
  sourcePickerRow.hidden = !catalog.length;
  if (!catalog.length) showSourceMenu(false);
  else if (!sourceMenu.hidden) renderSourceOptions();
}

function applyStatus(data) {
  activeReportScope = reportScopeParams(data);
  if (data.catalog) renderSourcePicker(data.catalog);
  const fileCount = `${data.uploads} ${data.uploads === 1 ? 'PDF' : 'PDFs'}`;
  const files = data.fileNames ?? [];
  const scope = data.uploads ? sourceLabel(data) : '';
  const location = currentChat && Object.keys(activeReportScope).length ? { chatId: currentChat, params: activeReportScope } : null;
  const reportSource = renderFileScope(scope && scope !== 'Selected files' && !files.length ? `${scope} · ${fileCount}` : scope,
    files, { location });
  const findingCount = data.review?.items.length ?? 0;
  reviewMeta.textContent = data.review ? `${findingCount} ${findingCount === 1 ? 'finding' : 'findings'}` : '';
  reviewFiles.replaceChildren(...(data.review && reportSource ? [reportSource.cloneNode(true)] : []));
  reviewDialogFiles.replaceChildren(...(data.review && reportSource ? [reportSource.cloneNode(true)] : []));
  reportsMeta.replaceChildren(...(reportSource ? [reportSource] : []));
  if (data.provider) {
    backendMode.textContent = data.provider === 'mock' ? 'Local analysis' : `Connected to ${data.provider === 'openai' ? 'OpenAI' : 'Anthropic'}`;
  }
  const links = [];
  for (const [kind, extension, title] of [['pdf', 'PDF', 'Download PDF'], ['excel', 'XLSX', 'Download Excel']]) {
    if (!data.reports?.[kind]) continue;
    const item = downloadTemplate.content.firstElementChild.cloneNode(true);
    const open = item.querySelector('.report-open');
    const link = item.querySelector('.report-save');
    open.dataset.preview = kind;
    open.dataset.reportUrl = data.reports[kind];
    open.textContent = kind === 'pdf' ? 'Open PDF' : 'Open Excel';
    link.href = data.reports[kind];
    link.setAttribute('aria-label', title);
    item.querySelector('.report-type').textContent = extension;
    links.push(item);
  }
  reportLinks.replaceChildren(...links);
  reportsPanel.hidden = !links.length;

  if (activeReview?.id === data.review?.id) return;
  if (reviewDialog.open) reviewDialog.close();
  activeReview = data.review;
  reviewStatus.textContent = '';
  reviewPanel.hidden = !activeReview;
  reviewItems.replaceChildren();
  if (!activeReview) return;

  for (const finding of activeReview.items) {
    const row = document.createElement('div');
    row.className = 'review-finding';
    const details = document.createElement('details');
    details.className = 'review-evidence';
    const title = document.createElement('summary');
    title.id = `finding-${finding.pid}`;
    title.textContent = finding.title;
    const evidence = document.createElement('p');
    evidence.textContent = finding.evidence || finding.rationale || '';
    const source = document.createElement('p');
    source.className = 'review-source';
    source.textContent = finding.source ? `${finding.source} · page ${finding.page || '?'}` : '';
    details.append(title, source, evidence);
    const decision = document.createElement('select');
    decision.name = String(finding.pid);
    decision.setAttribute('aria-labelledby', title.id);
    for (const value of activeReview.decisions) {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      option.selected = finding.decision === value;
      decision.append(option);
    }
    row.append(details, decision);
    reviewItems.append(row);
  }
}

async function refreshStatus() {
  const request = ++statusRequest;
  const chatId = currentChat;
  document.dispatchEvent(new CustomEvent('report-context-change', { detail: chatId }));
  applyStatus({ catalog: [] });
  reviewStatus.textContent = '';
  if (location.protocol === 'file:') {
    backendMode.textContent = 'Open via localhost';
    return;
  }
  try {
    const initialStatus = await startBrowserSession();
    const data = chatId ? await api(chatPath('/api/status', chatId)) : initialStatus;
    if (request === statusRequest) {
      applyStatus(data);
      if (chatId) await restoreAnswerFiles(chatId, data.catalog ?? []);
    }
  } catch {
    if (request === statusRequest) backendMode.textContent = 'Backend unavailable';
  }
}

function applyChatStatus(chatId, data) {
  if (currentChat !== chatId) return;
  ++statusRequest;
  applyStatus(data);
}

async function requestAnswer(message, files) {
  const requestId = message.key.slice(storagePrefix.length);
  const reply = { chatId: message.chatId, requestId, controller: new AbortController(), started: false };
  activeReply = reply;
  let scrollTarget;
  const batch = files.length ? { batch: requestId } : {};
  if (currentChat === message.chatId) {
    connectionStatus.textContent = files.length ? 'Uploading and analyzing the minutes…' : 'Waiting for the risk analyzer…';
  }
  updateComposer();
  try {
    await startBrowserSession();
    reply.controller.signal.throwIfAborted();
    for (const file of files) {
      await api(chatPath('/api/uploads', message.chatId, { name: file.name, ...batch }), {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: file,
      });
    }
    if (files.length) sourceSelections.delete(message.chatId);
    const turns = [...messages.values()]
      .filter((turn) => turn.chatId === message.chatId && turn.scopedAnswer && turn.answer)
      .sort((first, second) => first.savedAt - second.savedAt)
      .slice(-8);
    const previous = turns.at(-1);
    const history = turns.filter((turn) => turn.text)
      .map(({ text, answer, answerBatch, answerScope, answerSnapshot }) => ({
        text: text.slice(0, 3000), answer: answer.slice(0, 3000), batch: answerBatch, scope: answerScope,
        snapshot: answerSnapshot,
      }));
    const requestedSource = sourceSelections.get(message.chatId) ?? 'latest';
    reply.started = true;
    updateComposer();
    const response = await postJson(chatPath('/api/chat', message.chatId, batch), {
      question: message.text, analyzeUploads: Boolean(files.length), history,
      requestId,
      source: requestedSource,
      context: { scope: previous?.answerScope, snapshot: previous?.answerSnapshot },
    }, { signal: reply.controller.signal });
    if (response.stopped) reply.controller.abort();
    reply.controller.signal.throwIfAborted();

    const namedFile = pendingNamedFile?.file;
    pendingNamedFile = null;
    const current = messages.get(message.key);
    if (current && !deletedChats.has(message.chatId)) {
      const confirmedFile = namedFile && response.scope === 'selected' && response.fileNames?.length === 1
        && response.fileNames[0] === namedFile.name ? namedFile.id : null;
      const confirmedSource = response.selectedSource ?? confirmedFile;
      if (confirmedSource && (sourceSelections.get(message.chatId) ?? 'latest') === requestedSource) {
        sourceSelections.set(message.chatId, confirmedSource);
      }
      current.answer = response.answer;
      current.sources = response.sources;
      current.scopedAnswer = true;
      current.answerBatch = response.batch ?? null;
      current.answerScope = response.scope;
      current.answerSnapshot = response.snapshot;
      current.answerSource = response.uploads ? sourceLabel(response) : '';
      current.answerFiles = response.fileNames ?? [];
      persistReply(current);
    }
    applyChatStatus(message.chatId, response);
    if (response.action === 'export' && Object.keys(response.reports ?? {}).length) scrollTarget = reportsPanel;
    if (response.action === 'review' && response.review) scrollTarget = reviewPanel;
    if (currentChat === message.chatId) connectionStatus.textContent = '';
    render();
  } catch (error) {
    if (currentChat === message.chatId) {
      connectionStatus.textContent = reply.controller.signal.aborted ? 'Reply stopped.' : location.protocol === 'file:'
        ? 'Open the localhost website to get a backend response. Your message is in chat history.'
        : `${error.message} Your message is in chat history.`;
      if (files.length) refreshStatus();
    }
  } finally {
    pendingNamedFile = null;
    activeReply = null;
    updateComposer();
    if (currentChat === message.chatId) {
      if (scrollTarget) scrollTarget.scrollIntoView({ block: 'nearest' });
      else chatScroll.scrollTop = chatScroll.scrollHeight;
    }
  }
}

function render({ titlesOnly = false } = {}) {
  const chats = new Map();
  const orderedMessages = [...messages.values()].sort((first, second) => first.savedAt - second.savedAt);
  for (const message of orderedMessages) {
    if (!chats.has(message.chatId)) chats.set(message.chatId, []);
    chats.get(message.chatId).push(message);
  }

  const recentChats = [...chats.entries()].sort((first, second) => second[1].at(-1).savedAt - first[1].at(-1).savedAt);
  const terms = searchTerms(historySearch.value);
  const query = terms.join(' ');
  const exactMatches = query ? recentChats.filter(([, chat]) => searchTerms(chatTitle(chat[0])).join(' ') === query) : [];
  const matches = exactMatches.length ? exactMatches : recentChats.filter(([, chat]) => terms.every((term) =>
    chatTitle(chat[0]).toLowerCase().includes(term) || chat.some((message) =>
      [message.text, message.answer ?? '', ...message.attachments].some((value) => value.toLowerCase().includes(term)))));
  const entries = matches.map(([chatId, chat]) => {
    const entry = historyItem.content.firstElementChild.cloneNode(true);
    const button = entry.querySelector('.history-chat');
    const renameButton = entry.querySelector('.history-rename');
    const deleteButton = entry.querySelector('.history-delete');
    const title = chatTitle(chat[0]);
    entry.dataset.chatId = chatId;
    button.querySelector('span').textContent = title;
    button.title = title;
    if (chatId === currentChat) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => openChat(chatId));
    renameButton.setAttribute('aria-label', `Rename chat: ${title}`);
    renameButton.addEventListener('click', () => {
      chatToRename = chatId;
      renameInput.value = chatTitle(chat[0]);
      renameError.hidden = true;
      renameDialog.showModal();
      renameInput.select();
    });
    deleteButton.setAttribute('aria-label', `Delete chat: ${title}`);
    deleteButton.addEventListener('click', () => {
      chatToDelete = chatId;
      deleteDescription.textContent = `“${title}” and its messages will be removed from this browser.`;
      deleteError.hidden = true;
      deleteDialog.showModal();
    });
    return entry;
  });

  historyList.replaceChildren(...entries);
  historyEmpty.hidden = chats.size > 0;
  historyNoMatches.hidden = !chats.size || matches.length > 0;

  const chat = chats.get(currentChat);
  welcome.hidden = Boolean(chat);
  conversation.hidden = !chat;
  canvas.classList.toggle('has-chat', Boolean(chat));
  conversationTitle.textContent = chat ? chatTitle(chat[0]) : '';
  if (titlesOnly) return;
  messageList.replaceChildren(...(chat ?? []).flatMap((message) => message.answer
    ? [renderMessage(message), renderAnswer(message)]
    : [renderMessage(message)]));
}

function selectedFiles() {
  return draftAttachments.get(currentChat) ?? [];
}

function updateComposer() {
  const canStop = activeReply?.started && activeReply.chatId === currentChat;
  stopReplyButton.hidden = !canStop;
  submitButton.hidden = Boolean(canStop);
  submitButton.disabled = savingAttachments || Boolean(activeReply) || (!question.value.trim() && !selectedFiles().length);
  attachButton.disabled = savingAttachments;
  question.readOnly = savingAttachments;
  draftFileList.inert = savingAttachments;
  updateSourceIndicator();
}

function renderDraftFiles() {
  const rows = selectedFiles().map((file, index) => {
    const item = document.createElement('li');
    const name = document.createElement('span');
    const remove = document.createElement('button');
    name.textContent = file.name;
    name.title = file.name;
    remove.type = 'button';
    remove.className = 'file-remove';
    remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove ${file.name}`);
    remove.addEventListener('click', () => {
      const remaining = [...selectedFiles()];
      remaining.splice(index, 1);
      draftAttachments.set(currentChat, remaining);
      renderDraftFiles();
      updateComposer();
      attachButton.focus();
    });
    item.append(name, remove);
    return item;
  });
  draftFileList.replaceChildren(...rows);
  draftFileList.hidden = !rows.length;
}

function addFiles(files) {
  const accepted = files.filter((file) => /\.(pdf|zip)$/i.test(file.name));
  if (accepted.length) {
    draftAttachments.set(currentChat, [...selectedFiles(), ...accepted]);
    renderDraftFiles();
    updateComposer();
  }
  attachmentNotice.textContent = accepted.length === files.length ? '' : 'Choose PDF or ZIP files.';
}

function openChat(chatId) {
  if (currentChat !== chatId) {
    drafts.set(currentChat, question.value);
    currentChat = chatId;
    question.value = drafts.get(chatId) ?? '';
    connectionStatus.textContent = '';
    attachmentNotice.textContent = '';
    refreshStatus();
  }
  render();
  renderDraftFiles();
  updateComposer();
  if (chatId) conversationTitle.focus();
  else question.focus();
}

function forgetChat(chatId) {
  deletedChats.add(chatId);
  drafts.delete(chatId);
  draftAttachments.delete(chatId);
  sourceSelections.delete(chatId);
  chatTitles.delete(chatId);
  try {
    localStorage.removeItem(chatTitlePrefix + chatId);
  } catch {
    // The deletion marker keeps the chat hidden if its title cannot be removed.
  }
  if (chatToRename === chatId && renameDialog.open) renameDialog.close();
  clearDeletedMessages();
  if (currentChat === chatId) {
    currentChat = null;
    question.value = drafts.get(null) ?? '';
    connectionStatus.textContent = '';
    attachmentNotice.textContent = '';
    refreshStatus();
    renderDraftFiles();
    updateComposer();
  }
}

document.getElementById('rename-form').addEventListener('submit', (event) => {
  event.preventDefault();
  const title = renameInput.value.trim();
  if (!title) {
    renameError.textContent = 'Enter a chat name.';
    renameError.hidden = false;
    renameInput.focus();
    return;
  }
  try {
    if (deletedChats.has(chatToRename) || localStorage.getItem(deletedChatPrefix + chatToRename) !== null) {
      renameDialog.close();
      return;
    }
    localStorage.setItem(chatTitlePrefix + chatToRename, title);
  } catch {
    renameError.textContent = 'Couldn’t save the chat name in this browser.';
    renameError.hidden = false;
    return;
  }
  chatTitles.set(chatToRename, title);
  render({ titlesOnly: true });
  renameDialog.close();
});

document.getElementById('rename-cancel').addEventListener('click', () => renameDialog.close());
renameInput.addEventListener('input', () => { renameError.hidden = true; });
renameDialog.addEventListener('close', () => {
  const row = [...historyList.children].find((entry) => entry.dataset.chatId === chatToRename);
  const button = row?.querySelector('.history-rename') ?? newChatButton;
  button.focus({ preventScroll: true });
  chatToRename = null;
});

document.getElementById('delete-form').addEventListener('submit', (event) => {
  if (event.submitter?.value !== 'delete') return;
  event.preventDefault();
  if ([...messages.values()].some((message) => message.chatId === chatToDelete && message.stored)) {
    try {
      // Mark the whole chat deleted before removing its individual message records.
      localStorage.setItem(deletedChatPrefix + chatToDelete, '1');
    } catch {
      deleteError.hidden = false;
      return;
    }
  }
  forgetChat(chatToDelete);
  deleteDialog.close();
  render();
  newChatButton.focus({ preventScroll: true });
});

function showAttachmentSources() {
  attachmentSources.hidden = false;
  cloudSource.hidden = true;
  backToSources.hidden = true;
}

function browseFiles() {
  attachmentDialog.close();
  filePicker.click();
}

attachButton.addEventListener('click', () => {
  showAttachmentSources();
  attachmentDialog.showModal();
  computerButton.focus();
});
computerButton.addEventListener('click', browseFiles);
cloudBrowse.addEventListener('click', browseFiles);
backToSources.addEventListener('click', () => {
  showAttachmentSources();
  computerButton.focus();
});
attachmentSources.querySelectorAll('[data-provider]').forEach((button) => {
  button.addEventListener('click', () => {
    const provider = cloudProviders[button.dataset.provider];
    cloudInstructions.textContent = `Browse your synced ${provider.name} folder, or download the file from ${provider.name} first and then browse for it.`;
    cloudLink.textContent = `Open ${provider.name}`;
    cloudLink.href = provider.url;
    attachmentSources.hidden = true;
    cloudSource.hidden = false;
    backToSources.hidden = false;
    cloudBrowse.focus();
  });
});
filePicker.addEventListener('change', () => {
  if (filePicker.files.length) {
    addFiles([...filePicker.files]);
    question.focus();
  }
  filePicker.value = '';
});

newChatButton.addEventListener('click', () => openChat(null));
stopReplyButton.addEventListener('click', () => {
  const reply = activeReply;
  if (!reply?.started || reply.chatId !== currentChat || reply.controller.signal.aborted) return;
  postJson(chatPath('/api/stop', reply.chatId), { requestId: reply.requestId }).catch(() => {});
  reply.controller.abort();
  question.focus({ preventScroll: true });
});
historySearch.addEventListener('input', () => {
  render({ titlesOnly: true });
  historyList.scrollTop = 0;
});
sourceToggle.addEventListener('click', () => showSourceMenu(sourceMenu.hidden));
sourceSearch.addEventListener('input', renderSourceOptions);
sourceSearch.addEventListener('keydown', (event) => {
  if (event.isComposing || !['Enter', 'ArrowDown'].includes(event.key)) return;
  event.preventDefault();
  sourceOptions.querySelector('button')?.focus();
});
sourceOptions.addEventListener('click', (event) => {
  const choice = event.target.closest('[data-source]');
  if (!choice) return;
  sourceSelections.set(currentChat, choice.dataset.source);
  if (pendingNamedFile?.chatId === currentChat) pendingNamedFile = null;
  updateSourceIndicator();
  showSourceMenu(false);
  sourceToggle.focus({ preventScroll: true });
});
sourcePickerRow.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape' || sourceMenu.hidden) return;
  event.preventDefault();
  showSourceMenu(false);
  sourceToggle.focus({ preventScroll: true });
});
document.addEventListener('pointerdown', (event) => {
  if (!sourceMenu.hidden && !sourcePickerRow.contains(event.target)) showSourceMenu(false);
});
openReview.addEventListener('click', () => reviewDialog.showModal());
document.getElementById('close-review').addEventListener('click', () => reviewDialog.close());
reviewForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!activeReview || finishReview.disabled) return;
  const chatId = currentChat;
  const reviewId = activeReview.id;
  const scope = activeReportScope;
  finishReview.disabled = true;
  reviewStatus.textContent = 'Generating the PDF and Excel reports…';
  try {
    const decisions = Object.fromEntries(new FormData(reviewForm));
    const data = await postJson(chatPath('/api/review', chatId, scope), { id: reviewId, decisions });
    if (currentChat === chatId && activeReview?.id === reviewId) {
      applyChatStatus(chatId, data);
      reviewStatus.textContent = '';
      reportsPanel.scrollIntoView({ block: 'nearest' });
      reportLinks.querySelector('a')?.focus({ preventScroll: true });
    }
  } catch (error) {
    if (currentChat === chatId && activeReview?.id === reviewId) reviewStatus.textContent = error.message;
  } finally {
    finishReview.disabled = false;
  }
});

question.addEventListener('input', updateComposer);
question.addEventListener('paste', (event) => {
  const clipboard = event.clipboardData;
  if (!clipboard) return;
  const files = Array.from(clipboard.files ?? []);
  if (!files.length) {
    for (const item of clipboard.items ?? []) {
      if (item.kind !== 'file') continue;
      const file = item.getAsFile();
      if (file) files.push(file);
    }
  }
  if (files.length) {
    event.preventDefault();
    if (!savingAttachments) addFiles(files);
  }
});
question.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!submitButton.disabled) draftForm.requestSubmit(submitButton);
});
draftForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const files = selectedFiles();
  const text = question.value.trim();
  if (savingAttachments || activeReply || (!text && !files.length)) return;
  const namedFile = namedFileInQuestion(text);

  const id = crypto.getRandomValues(new Uint32Array(4)).join('-');
  const key = storagePrefix + id;
  const draftChat = currentChat;
  const message = { chatId: draftChat ?? id, text, savedAt: Date.now(), attachments: files.map((file) => file.name) };
  let stored = false;
  let filesStored = false;

  attachmentNotice.textContent = files.length ? 'Saving attachments…' : '';
  savingAttachments = Boolean(files.length);
  updateComposer();
  try {
    if (files.length) {
      await accessAttachments('readwrite', (store) => store.put(files, key));
      filesStored = true;
    }
    if (deletedChats.has(message.chatId) || localStorage.getItem(deletedChatPrefix + message.chatId) !== null) {
      if (filesStored) discardAttachments(key);
      forgetChat(message.chatId);
      render();
      return;
    }
    // Give each message its own key so saves in different tabs cannot overwrite one another.
    localStorage.setItem(key, JSON.stringify(message));
    stored = true;
  } catch {
    if (files.length) {
      if (filesStored) discardAttachments(key);
      attachmentNotice.textContent = 'The files couldn’t be saved in this browser. Your draft is still here.';
      return;
    }
    storageNotice.hidden = false;
  } finally {
    savingAttachments = false;
    updateComposer();
  }

  const savedMessage = { ...message, key, stored };
  messages.set(key, savedMessage);
  pendingNamedFile = namedFile ? { chatId: message.chatId, file: namedFile } : null;
  drafts.delete(draftChat);
  draftAttachments.delete(draftChat);
  const submittedHere = currentChat === draftChat;
  if (submittedHere) {
    if (currentChat !== message.chatId) {
      ++statusRequest;
      applyStatus({});
    }
    currentChat = message.chatId;
    question.value = '';
    attachmentNotice.textContent = '';
  }
  render();
  renderDraftFiles();
  updateComposer();
  if (submittedHere) {
    question.focus({ preventScroll: true });
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }
  await requestAnswer(savedMessage, files);
});

window.addEventListener('storage', (event) => {
  if (event.storageArea !== localStorage) return;
  if (event.key === null) {
    for (const [key, message] of messages) {
      if (message.attachments.length) discardAttachments(key);
    }
    messages.clear();
    deletedChats.clear();
    chatTitles.clear();
    sourceSelections.clear();
  } else if (event.key.startsWith(deletedChatPrefix) && event.newValue !== null) {
    forgetChat(event.key.slice(deletedChatPrefix.length));
  } else if (event.key.startsWith(storagePrefix)) {
    if (event.newValue === null) {
      if (messages.get(event.key)?.attachments.length) discardAttachments(event.key);
      messages.delete(event.key);
    } else {
      readStoredMessage(event.key, event.newValue);
    }
    clearDeletedMessages();
  } else if (event.key.startsWith(chatTitlePrefix)) {
    const chatId = event.key.slice(chatTitlePrefix.length);
    if (event.newValue) chatTitles.set(chatId, event.newValue);
    else chatTitles.delete(chatId);
    render({ titlesOnly: true });
    return;
  } else {
    return;
  }
  render();
});

render();
updateComposer();
refreshStatus();
