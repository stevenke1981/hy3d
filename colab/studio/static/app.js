"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("build-form");
const imageInput = byId("image");
const dropzone = byId("dropzone");
const modelInput = byId("model");
const modelDropzone = byId("model-dropzone");
const motion = byId("motion");
const rigType = byId("rig-type");
const imagePreview = byId("image-preview");
const steps = byId("steps");
const printHeight = byId("print-height");
const pbr = byId("pbr");
const generate = byId("generate");
const viewer = byId("viewer");
const animationToggle = byId("animation-toggle");
const previewChoices = byId("preview-choices");
const repairProvider = byId("repair-provider");
const repairSelected = byId("repair-selected");
const preset = byId("preset");
const preflight = byId("preflight");
const resumeList = byId("resume-list");
const apiBase = new URL("./api/", document.baseURI);
const token = document.querySelector('meta[name="hy3d-session-token"]').content;
const sessionHeaders = { "X-HY3D-Token": token };
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const preflightMaxAge = 30_000;

const imageTypes = new Set(["image/png", "image/jpeg", "image/webp"]);
const stageNames = {
  queued: "已加入佇列",
  loading: "載入模型",
  preprocessing: "正在準備圖片",
  remove_background: "正在去背",
  background: "正在去背",
  shape: "正在生成 3D 網格",
  geometry: "正在生成 3D 網格",
  inference: "正在生成 3D 網格",
  paint: "正在生成 PBR 貼圖",
  texture: "正在生成 PBR 貼圖",
  pbr: "正在生成 PBR 貼圖",
  processing: "正在處理 GLB",
  animation: "正在製作動畫",
  rig: "正在綁定骨架",
  rigging: "正在綁定骨架",
  binding: "正在綁定骨架",
  print: "正在處理列印網格",
  export: "正在匯出檔案",
  complete: "生成完成",
};

let uploadLimit = 16;
let modelLimit = 32;
let repairLimit = 64;
let openaiConfigured = false;
let repairSource = null;
let imageObjectUrl = "";
let busy = false;
let activePreview = null;
let previewTimer = null;
let previewFinished = false;
let viewerUnavailable = false;
let resourceSnapshot = null;
let resourceRequest = null;
let resourceExpiry = null;
let resumeListRequest = 0;
let resuming = false;

function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

function apiError(message, status) {
  const error = new Error(message);
  error.status = status;
  return error;
}

async function requestJson(path, options) {
  let response;
  try {
    response = await fetch(new URL(path, apiBase), { cache: "no-store", ...options });
  } catch {
    throw apiError("目前無法連線至 Colab 後端。");
  }
  let payload;
  try {
    payload = await response.json();
  } catch {
    // A restarting runtime can respond with a proxy page.
  }
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) {
      throw apiError("連線憑證已失效，請重新開啟 Colab 工作台。", response.status);
    }
    const serverText = [payload?.error, payload?.message, payload?.detail]
      .find((value) => typeof value === "string" && value.trim());
    throw apiError(serverText || "Colab 後端無法處理這次請求。", response.status);
  }
  if (!payload || typeof payload !== "object") {
    throw apiError("Colab 後端沒有回傳可讀取的資料。", response.status);
  }
  return payload;
}

async function refreshHealth() {
  const indicator = byId("connection");
  try {
    const health = await requestJson("health");
    const ready = health.status === "ready";
    indicator.dataset.state = ready ? "ready" : "offline";
    const gpu = typeof health.gpu === "string" && health.gpu.trim();
    setText(byId("connection-text"), ready ? (gpu || "Colab 已就緒") : "Colab 尚未就緒");
    if (Number.isFinite(health.max_upload_mb) && health.max_upload_mb > 0) {
      uploadLimit = health.max_upload_mb;
      if (!busy) readImage();
    }
    if (Number.isFinite(health.max_model_mb) && health.max_model_mb > 0) modelLimit = health.max_model_mb;
    if (Number.isFinite(health.repair?.max_upload_mb) && health.repair.max_upload_mb > 0) {
      repairLimit = health.repair.max_upload_mb;
    }
    openaiConfigured = health.repair?.openai_configured === true;
    syncRepairProvider();
    if (!busy) readModel();
  } catch {
    indicator.dataset.state = "offline";
    setText(byId("connection-text"), "Colab 尚未連線");
  }
}

function fileError(input, zone, message) {
  const isImage = input === imageInput;
  const notice = byId(isImage ? "image-error" : "model-error");
  notice.textContent = message;
  notice.hidden = !message;
  input.setCustomValidity(message);
  input.setAttribute("aria-invalid", String(Boolean(message)));
  const helpIds = isImage ? "upload-limit background-help" : "model-limit model-help";
  input.setAttribute("aria-describedby", helpIds + (message ? " " + notice.id : ""));
  zone.classList.toggle("has-error", Boolean(message));
}

function imageError(message) {
  fileError(imageInput, dropzone, message);
}

function modelError(message) {
  fileError(modelInput, modelDropzone, message);
}

function clearImagePreview() {
  if (imageObjectUrl) URL.revokeObjectURL(imageObjectUrl);
  imageObjectUrl = "";
  imagePreview.removeAttribute("src");
  imagePreview.hidden = true;
  byId("file-action").textContent = "選擇或拖曳圖片";
  byId("file-action").removeAttribute("title");
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 ** 2) return (bytes / 1024).toFixed(0) + " KB";
  return (bytes / 1024 ** 2).toFixed(1) + " MB";
}

function spaceGb(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "未回報";
  return (bytes / 10 ** 9).toLocaleString("zh-TW", { maximumFractionDigits: 2 }) + " GB";
}

function displayNotices(list, notices) {
  list.replaceChildren();
  for (const notice of notices) {
    const item = document.createElement("li");
    item.textContent = notice;
    list.append(item);
  }
  list.hidden = !notices.length;
}

function readImage() {
  imageError("");
  clearImagePreview();
  const limit = byId("upload-limit");
  limit.textContent = "PNG、JPEG、WebP · 上限 " + uploadLimit + " MB";
  const file = imageInput.files?.[0];
  if (!file) return;
  if (!imageTypes.has(file.type) && (file.type || !/\.(png|jpe?g|webp)$/i.test(file.name))) {
    imageError("請選擇 PNG、JPEG 或 WebP 圖片。");
    return;
  }
  if (!file.size) {
    imageError("這張圖片沒有可讀取的內容，請重新選擇檔案。");
    return;
  }
  if (file.size > uploadLimit * 1024 ** 2) {
    imageError("圖片已超過 " + uploadLimit + " MB，請縮小後再上傳。");
    return;
  }
  imageObjectUrl = URL.createObjectURL(file);
  imagePreview.src = imageObjectUrl;
  imagePreview.hidden = false;
  byId("file-action").textContent = file.name;
  byId("file-action").title = file.name;
  limit.textContent = formatBytes(file.size) + " · 點選可更換圖片";
}

imageInput.addEventListener("change", readImage);
imageInput.addEventListener("invalid", () => {
  if (!imageInput.files?.length && !imageInput.validity.customError) {
    imageError("請先選擇一張圖片。");
  }
});
imagePreview.addEventListener("error", () => {
  if (!imageObjectUrl) return;
  clearImagePreview();
  imageError("瀏覽器無法讀取這張圖片，請更換檔案。");
});

async function validGlbHeader(file) {
  try {
    const header = new DataView(await file.slice(0, 12).arrayBuffer());
    return header.byteLength === 12 &&
      header.getUint32(0, true) === 0x46546c67 &&
      header.getUint32(4, true) === 2 &&
      header.getUint32(8, true) === file.size;
  } catch {
    return false;
  }
}

async function readModel() {
  modelError("");
  const label = byId("model-action");
  const detail = byId("model-limit");
  const isRepair = entryMode() === "repair";
  const limit = isRepair ? repairLimit : modelLimit;
  label.textContent = isRepair && repairSource ? "選擇或拖曳另一個 GLB" : "選擇或拖曳 GLB";
  label.removeAttribute("title");
  detail.textContent = "GLB · 上限 " + limit + " MB";
  const file = modelInput.files?.[0];
  if (!file) return;
  if (!/\.glb$/i.test(file.name)) {
    modelError("請選擇 .glb 檔案。");
    return;
  }
  if (file.size > limit * 1024 ** 2) {
    modelError("這個 GLB 已超過 " + limit + " MB。");
    return;
  }
  const valid = await validGlbHeader(file);
  if (modelInput.files?.[0] !== file) return;
  if (!valid) {
    modelError("這個 GLB 檔案不完整或格式有誤，請更換檔案。");
    return;
  }
  label.textContent = file.name;
  label.title = file.name;
  detail.textContent = formatBytes(file.size) + " · 點選可更換 GLB";
}

function selectUploadedModel() {
  if (entryMode() === "repair") {
    repairSource = null;
    syncControls();
  }
  readModel();
}

modelInput.addEventListener("change", selectUploadedModel);
modelInput.addEventListener("invalid", () => {
  if (!modelInput.files?.length && !modelInput.validity.customError) {
    modelError(entryMode() === "repair" ? "請先選擇要修復的 GLB。" : "請先選擇一個未綁骨的 GLB。");
  }
});

function setupDropzone(zone, input, readFile, reportError, maxFilesMessage) {
  for (const eventName of ["dragenter", "dragover"]) {
    zone.addEventListener(eventName, (event) => {
      if (!Array.from(event.dataTransfer?.types ?? []).includes("Files")) return;
      event.preventDefault();
      if (!busy) zone.classList.add("is-dragging");
    });
  }
  zone.addEventListener("dragleave", (event) => {
    if (!zone.contains(event.relatedTarget)) zone.classList.remove("is-dragging");
  });
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("is-dragging");
    if (busy) return;
    const files = event.dataTransfer?.files;
    if (!files?.length) return;
    if (files.length !== 1) {
      input.value = "";
      readFile();
      reportError(maxFilesMessage);
      return;
    }
    try {
      input.files = files;
      readFile();
    } catch {
      reportError("請點選上傳區選擇檔案。");
    }
  });
}

setupDropzone(dropzone, imageInput, readImage, imageError, "每次可上傳一張圖片。");
setupDropzone(modelDropzone, modelInput, selectUploadedModel, modelError, "每次可上傳一個 GLB。");

function entryMode() {
  return form.querySelector('input[name="entry_mode"]:checked').value;
}

function purpose() {
  return entryMode() === "rig" ? "animation" :
    form.querySelector('input[name="purpose"]:checked').value;
}

function resourceQuery() {
  const mode = entryMode() === "image" ? "generate" : entryMode();
  const output = mode === "generate" ? purpose() : "animation";
  return new URLSearchParams({
    mode, purpose: output, pbr: String(mode === "generate" && output !== "print" && pbr.checked),
  }).toString();
}

function hasResourceBlock() {
  return resourceSnapshot?.result.allowed === false && resourceSnapshot.query === resourceQuery() &&
    Date.now() - resourceSnapshot.checkedAt < preflightMaxAge;
}

function syncActions() {
  generate.disabled = busy || hasResourceBlock();
  for (const button of resumeList.querySelectorAll("button")) button.disabled = busy;
  byId("resume-refresh").disabled = busy;
}

function showResourceReport(result) {
  const { gpu, drive, allowed } = result;
  const gib = (mib) => (mib / 1024).toLocaleString("zh-TW", { maximumFractionDigits: 1 });
  const memory = Number.isFinite(gpu?.free_mib) ? gib(gpu.free_mib) + " GiB" : "未回報";
  setText(byId("preflight-gpu"), memory);
  setText(byId("preflight-drive"), spaceGb(drive?.free_bytes));
  const weights = drive?.missing_weights_bytes;
  const needed = Number.isFinite(weights) && weights > 0 ? "（含權重 " + spaceGb(weights) + "）" : "";
  setText(byId("preflight-space"), spaceGb(drive?.required_bytes) + needed);
  byId("preflight-facts").hidden = false;

  const notices = [
    ...(Array.isArray(result.blocking) ? result.blocking : []),
    ...(Array.isArray(result.warnings) ? result.warnings : []),
    ...(Array.isArray(result.checks) ? result.checks
      .filter((check) => ["blocked", "unknown"].includes(check?.status))
      .map((check) => check.detail) : []),
  ].filter((message) => typeof message === "string" && message.trim());
  displayNotices(byId("preflight-notices"), [...new Set(notices)]);
  preflight.dataset.state = !allowed ? "blocked" : notices.length ? "unknown" : "ready";
  setText(byId("preflight-status"), !allowed ? "請先調整" : notices.length ? "請確認提示" : "可送出");
  byId("preflight-disable-pbr").hidden = allowed ||
    entryMode() !== "image" || purpose() === "print" || !pbr.checked;
}

async function refreshPreflight() {
  clearTimeout(resourceExpiry);
  resourceRequest?.abort();
  const request = new AbortController();
  const query = resourceQuery();
  resourceRequest = request;
  const timeout = setTimeout(() => request.abort(), 8000);
  resourceSnapshot = null;
  preflight.dataset.state = "checking";
  setText(byId("preflight-status"), "正在檢查");
  byId("preflight-facts").hidden = true;
  byId("preflight-disable-pbr").hidden = true;
  displayNotices(byId("preflight-notices"), []);
  syncActions();
  try {
    const result = await requestJson("preflight?" + query, { headers: sessionHeaders, signal: request.signal });
    if (resourceRequest !== request) return null;
    if (typeof result.allowed !== "boolean") throw Error("Invalid preflight response");
    showResourceReport(result);
    resourceSnapshot = { query, result, checkedAt: Date.now() };
    syncActions();
    if (!result.allowed) {
      resourceExpiry = setTimeout(() => {
        resourceSnapshot = null;
        preflight.dataset.state = "unknown";
        setText(byId("preflight-status"), "需重新檢查");
        syncActions();
      }, preflightMaxAge);
    }
    return result;
  } catch {
    if (resourceRequest !== request) return null;
    preflight.dataset.state = "unknown";
    setText(byId("preflight-status"), "暫時無法檢查");
    displayNotices(byId("preflight-notices"), ["送出時會由 Colab 再檢查資源。"]);
    syncActions();
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

byId("preflight-refresh").addEventListener("click", refreshPreflight);
byId("preflight-disable-pbr").addEventListener("click", () => {
  pbr.checked = false;
  syncControls();
  byId("preflight-refresh").focus();
  void refreshPreflight();
});

function actionText(completed = false) {
  if (entryMode() === "repair") {
    if (repairProvider.value === "openai") return "使用 GPT-6.2 Sol 修復";
    return completed ? "再次檢查並修復" : "一鍵修復模型";
  }
  if (entryMode() === "rig") return completed ? "再綁定一個 GLB" : "一鍵綁骨架";
  if (purpose() === "print") return completed ? "再生成一個" : "開始生成";
  return completed ? "再生成並綁骨" : "生成並自動綁骨";
}

function syncControls() {
  for (const control of form.elements) control.disabled = busy;
  const mode = entryMode();
  const isImage = mode === "image";
  const isRepair = mode === "repair";
  const output = purpose();
  const animation = !isRepair && output !== "print";
  const printing = isImage && output !== "animation";
  const texturing = isImage && animation;
  const paintSettings = texturing && pbr.checked;
  const quadruped = rigType.value === "quadruped";

  setText(byId("settings-title"), isRepair ? "修復設定" : mode === "rig" ? "綁骨設定" : "生成設定");
  byId("image-upload").hidden = !isImage;
  byId("model-upload").hidden = isImage;
  byId("repair-source").hidden = !isRepair || !repairSource;
  setText(byId("repair-source-name"), repairSource?.name || "");
  setText(byId("model-help"), isRepair ? "接受已有骨架或動畫的 GLB。修補可安全處理的小破孔和異常三角面，結果另存。" : "請選擇未綁骨的角色 GLB。");
  byId("repair-settings").hidden = !isRepair;
  byId("purpose-field").hidden = !isImage;
  byId("preset-field").hidden = !isImage;
  byId("steps-field").hidden = !isImage;
  byId("shape-fields").hidden = !isImage;
  byId("animation-fields").hidden = !animation;
  byId("hair-field").hidden = quadruped;
  byId("rig-type-hint").hidden = !quadruped;
  byId("image-output-fields").hidden = !isImage;
  byId("pbr-field").hidden = !texturing;
  byId("paint-fields").hidden = !paintSettings;
  byId("height-field").hidden = !printing;

  imageInput.disabled = busy || !isImage;
  modelInput.disabled = busy || isImage;
  modelInput.required = !isRepair || !repairSource;
  repairProvider.disabled = busy || !isRepair;
  repairSelected.disabled = busy;
  byId("purpose-field").disabled = busy || !isImage;
  preset.disabled = busy || !isImage;
  steps.disabled = busy || !isImage;
  byId("octree").disabled = busy || !isImage;
  byId("seed").disabled = busy || !isImage;
  rigType.disabled = busy || !animation;
  motion.disabled = busy || !animation;
  byId("hair").disabled = busy || !animation || quadruped;
  pbr.disabled = busy || !texturing;
  byId("paint-faces").disabled = busy || !paintSettings;
  byId("matte").disabled = busy || !paintSettings;
  printHeight.disabled = busy || !printing;

  const greeting = motion.querySelector('option[value="greeting"]');
  greeting.disabled = quadruped;
  greeting.hidden = quadruped;
  if (quadruped && motion.value === "greeting") motion.value = "idle";
  if (quadruped) rigType.setAttribute("aria-describedby", "rig-type-hint");
  else rigType.removeAttribute("aria-describedby");
  syncActions();
}

function syncRepairProvider() {
  repairProvider.querySelector('[value="openai"]').disabled = !openaiConfigured;
  if (!openaiConfigured) repairProvider.value = "local";
  let help = "在 Colab 的「密鑰」設定 OPENAI_API_KEY，允許筆記本存取後重新啟動工作臺，即可使用 GPT-6.2 Sol。";
  if (openaiConfigured) {
    help = repairProvider.value === "openai" ? "送出修復時，僅將破損計數和網格統計傳送給 OpenAI。" :
      "在 Colab 檢查並修補。可切換至 GPT-6.2 Sol 診斷。";
  }
  setText(byId("repair-provider-help"), help);
}

form.addEventListener("change", (event) => {
  if (event.target === preset) {
    const anime = preset.value === "anime";
    if (anime) {
      byId("octree").value = "384";
      byId("paint-faces").value = "100000";
      byId("matte").checked = true;
    }
    byId("preset-help").hidden = !anime;
  }
  if (event.target === repairProvider) {
    syncRepairProvider();
    if (!busy) setText(generate, actionText());
  }
  if (["entry_mode", "purpose", "rig_type", "pbr"].includes(event.target.name)) {
    syncControls();
    if (!busy) setText(generate, actionText());
    if (event.target.name !== "rig_type") void refreshPreflight();
    if (event.target.name !== "entry_mode" || busy) return;
    readModel();
    if (!activePreview && byId("downloads").hidden) {
      setJobError("");
      const mode = entryMode();
      const emptyState = {
        repair: ["等待修復模型", "上傳 GLB 並開始修復後，可在此查看結果。"],
        rig: ["等待綁定骨架", "上傳未綁骨 GLB 並開始綁定後，即可預覽結果。"],
        image: ["等待生成模型", "上傳圖片並開始生成後，模型會顯示在這裡。"],
      };
      setPreviewMessage(...emptyState[mode]);
    }
  }
});

steps.addEventListener("input", () => setText(byId("steps-value"), steps.value));
for (const input of [byId("seed"), printHeight]) {
  input.addEventListener("input", () => {
    input.setCustomValidity("");
    if (input.validity.valid) input.setAttribute("aria-invalid", "false");
  });
  input.addEventListener("invalid", () => {
    const message = input === printHeight ? "請輸入 50 到 200 mm 的整數高度。" : "請輸入整數種子或將欄位留空。";
    input.setCustomValidity(message);
    input.setAttribute("aria-invalid", "true");
  });
}

function setBusy(value, buttonText) {
  busy = value;
  syncControls();
  setText(generate, buttonText);
}

function setProgress(label, value) {
  byId("job-progress").hidden = false;
  setText(byId("job-stage"), label);
  if (resuming) setText(byId("resume-status"), label);
  const bar = byId("progress-bar");
  if (Number.isFinite(value)) {
    const percentage = Math.round(Math.max(0, Math.min(100, value)));
    bar.value = percentage;
    setText(byId("job-percent"), percentage + "%");
  } else {
    bar.removeAttribute("value");
    setText(byId("job-percent"), "");
  }
}

function setJobError(message) {
  const notice = byId("job-error");
  notice.hidden = !message;
  setText(notice, message);
}

function setPreviewMessage(title, help) {
  byId("preview-message").hidden = false;
  setText(byId("preview-title"), title);
  setText(byId("preview-help"), help);
}

function clearPreview() {
  clearTimeout(previewTimer);
  activePreview = null;
  previewFinished = false;
  viewer.hidden = true;
  viewer.removeAttribute("src");
  byId("viewer-actions").hidden = true;
  animationToggle.hidden = true;
  repairSelected.hidden = true;
}

function browserPreviewError() {
  if (!activePreview) return;
  viewer.hidden = true;
  byId("viewer-actions").hidden = true;
  setPreviewMessage("無法顯示模型", "你仍可以下載 GLB，使用 3D 軟體開啟。");
}

byId("viewer-module").addEventListener("error", () => {
  viewerUnavailable = true;
  browserPreviewError();
});

function updatePlayback() {
  const playable = viewer.availableAnimations?.length > 0;
  animationToggle.hidden = !playable;
  if (playable) setText(animationToggle, viewer.paused ? "播放動畫" : "暫停動畫");
}

viewer.addEventListener("load", () => {
  if (!activePreview || viewer.hidden) return;
  clearTimeout(previewTimer);
  byId("preview-message").hidden = true;
  byId("viewer-actions").hidden = false;
  updatePlayback();
});
viewer.addEventListener("error", browserPreviewError);
viewer.addEventListener("play", updatePlayback);
viewer.addEventListener("pause", updatePlayback);
viewer.addEventListener("finished", () => {
  if (!activePreview || activePreview.looping) return;
  previewFinished = true;
  viewer.pause();
  updatePlayback();
});
animationToggle.addEventListener("click", () => {
  if (!viewer.paused) {
    viewer.pause();
  } else if (activePreview?.looping === false) {
    if (previewFinished) viewer.currentTime = 0;
    previewFinished = false;
    viewer.play({ repetitions: 1 });
  } else {
    viewer.play();
  }
  updatePlayback();
});

byId("reset-camera").addEventListener("click", () => {
  viewer.cameraOrbit = "0deg 82deg auto";
  viewer.cameraTarget = "auto auto auto";
  viewer.fieldOfView = "auto";
  viewer.jumpCameraToGoal?.();
});

function safeFileUrl(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  try {
    const url = new URL(value, document.baseURI);
    if ((url.protocol === "http:" || url.protocol === "https:") && url.origin === location.origin) {
      return url;
    }
  } catch {
    return null;
  }
  return null;
}

function outputLabel(kind) {
  if (kind === "original") return "修復前 GLB";
  if (kind === "repaired") return "修復後 GLB";
  if (/anim/i.test(kind)) return "動畫 GLB";
  if (/print/i.test(kind)) return "3D 列印檔案";
  if (/report|validation/i.test(kind)) return "驗證報告";
  return "結果檔案";
}

function isPreviewFile(file) {
  return /\.glb$/i.test(file.url.pathname) ||
    /^(animation|animated|animation_glb|print_glb)$/i.test(file.kind);
}

function previewFile(file, toggleButton) {
  clearPreview();
  activePreview = file;
  repairSelected.hidden = !file.repairSource;
  for (const button of previewChoices.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === toggleButton));
  }
  if (viewerUnavailable) {
    browserPreviewError();
    return;
  }
  setPreviewMessage("正在載入 3D 模型", "模型準備完成後即可旋轉與縮放。");
  viewer.setAttribute("alt", file.label);
  viewer.toggleAttribute("autoplay", file.looping && !reducedMotion.matches && /anim/i.test(file.kind));
  viewer.hidden = false;
  viewer.setAttribute("src", file.url.href);
  previewTimer = setTimeout(() => {
    if (!customElements.get("model-viewer")) browserPreviewError();
  }, 7000);
}

repairSelected.addEventListener("click", () => {
  if (busy || !activePreview?.repairSource) return;
  repairSource = activePreview.repairSource;
  modelInput.value = "";
  const mode = byId("repair-mode");
  mode.checked = true;
  syncControls();
  void refreshPreflight();
  readModel();
  setText(generate, actionText());
  setJobError("");
  byId("job-progress").hidden = true;
  mode.focus();
});

function renderRepairSummary(repair) {
  byId("repair-summary").hidden = !repair;
  if (!repair) return;
  const openai = repair.provider === "openai";
  setText(byId("repair-summary-provider"), openai ? "GPT-6.2 Sol 診斷" : "本機修復");
  setText(byId("repair-summary-status"), repair.changed ? "已另存修復後的 GLB。" : "未套用網格修改，已保留原檔。");
  const detail = byId("repair-summary-detail");
  const summary = typeof repair.summary === "string" && repair.summary.trim();
  setText(detail, summary || "");
  detail.hidden = !summary;
  const fallback = byId("repair-summary-fallback");
  const fallbackReason = typeof repair.fallback_reason === "string" && repair.fallback_reason.trim();
  setText(fallback, fallbackReason ? "已改用本機檢查與修復。" + fallbackReason : "");
  fallback.hidden = !fallbackReason;

  const warnings = byId("repair-warnings");
  const notices = Array.isArray(repair.warnings) ? repair.warnings.filter((warning) =>
    typeof warning === "string" && warning.trim()).slice(0, 3) : [];
  displayNotices(warnings, notices);

  const metrics = byId("repair-metrics");
  const labels = {
    degenerate_triangles: "退化三角面",
    duplicate_triangles: "重複三角面",
    repairable_holes: "可修補破孔",
    nonmanifold_edges: "非流形邊",
    skipped_primitives: "略過的網格區塊",
  };
  metrics.replaceChildren();
  for (const [key, label] of Object.entries(labels)) {
    const before = repair.before?.[key];
    const after = repair.after?.[key];
    if (!Number.isFinite(before) || !Number.isFinite(after)) continue;
    if (["nonmanifold_edges", "skipped_primitives"].includes(key) && !before && !after) continue;
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    term.textContent = label;
    value.textContent = before.toLocaleString("zh-TW") + " → " + after.toLocaleString("zh-TW");
    value.setAttribute("aria-label", "修復前 " + before + "，修復後 " + after);
    row.append(term, value);
    metrics.append(row);
  }
  metrics.hidden = !metrics.childElementCount;
}

function renderQualitySummary(quality) {
  const section = byId("quality-summary");
  section.hidden = !quality;
  byId("quality-jump").hidden = !quality;
  if (!quality) return;
  const statuses = { pass: "網格掃描通過", warning: "有項目待確認", incomplete: "部分檢查未完成" };
  section.dataset.state = Object.hasOwn(statuses, quality.status) ? quality.status : "incomplete";
  setText(byId("quality-status"), statuses[section.dataset.state]);
  const detail = typeof quality.summary === "string" ? quality.summary.trim() : "";
  setText(byId("quality-detail"), detail);
  byId("quality-detail").hidden = !detail;
  const notices = Array.isArray(quality.warnings) ?
    quality.warnings.filter((item) => typeof item === "string" && item.trim()) : [];
  displayNotices(byId("quality-warnings"), notices);

  const metrics = byId("quality-metrics");
  const labels = {
    boundary_edges: "開放邊", nonmanifold_edges: "非流形邊", repairable_holes: "可修補破孔",
    duplicate_triangles: "重複三角面", degenerate_triangles: "退化三角面",
  };
  metrics.replaceChildren();
  for (const [key, label] of Object.entries(labels)) {
    const count = quality.metrics?.[key];
    if (!Number.isFinite(count)) continue;
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    const row = document.createElement("div");
    term.textContent = label;
    value.textContent = count.toLocaleString("zh-TW");
    row.append(term, value);
    metrics.append(row);
  }
  metrics.hidden = !metrics.childElementCount;

  const views = byId("quality-views");
  views.replaceChildren();
  for (const view of Array.isArray(quality.views) ? quality.views : []) {
    const url = safeFileUrl(view?.url);
    const label = typeof view?.label === "string" && view.label.trim();
    if (!url || !label || !["front", "side", "face"].includes(view.kind) || !/\.png$/i.test(url.pathname)) continue;
    const link = document.createElement("a");
    const image = document.createElement("img");
    const caption = document.createElement("span");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener";
    link.dataset.kind = view.kind;
    link.setAttribute("aria-label", "放大" + label + "（在新分頁開啟）");
    image.src = url.href;
    image.alt = "匯出模型的" + label;
    image.loading = "lazy";
    caption.textContent = label;
    link.append(image, caption);
    views.append(link);
  }
  views.hidden = !views.childElementCount;
}

function renderResults(job) {
  renderRepairSummary(job.mode === "repair" ? job.repair : null);
  renderQualitySummary(job.quality);
  const files = [];
  const looping = job.looping !== false;
  for (const file of Array.isArray(job.files) ? job.files : []) {
    const url = safeFileUrl(file?.url);
    if (!url) continue;
    const kind = typeof file.kind === "string" ? file.kind : "";
    const label = typeof file.label === "string" && file.label.trim() ? file.label : outputLabel(kind);
    const eligible = ["animation", "print", "original", "repaired"].includes(kind) &&
      typeof job.id === "string" && typeof file.name === "string" && /\.glb$/i.test(file.name) &&
      Number.isFinite(file.bytes) && file.bytes <= repairLimit * 1024 ** 2;
    const source = eligible ? { jobId: job.id, name: file.name } : null;
    files.push({ url, kind, label, bytes: file.bytes, looping, repairSource: source });
  }
  const list = byId("file-list");
  list.replaceChildren();
  for (const file of files) {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const name = document.createElement("span");
    const meta = document.createElement("span");
    link.href = file.url.href;
    link.setAttribute("download", "");
    name.className = "file-name";
    name.textContent = file.label;
    meta.className = "file-meta";
    const size = formatBytes(file.bytes);
    meta.textContent = size ? "下載 · " + size : "下載";
    link.append(name, meta);
    item.append(link);
    list.append(item);
  }
  byId("downloads").hidden = files.length === 0;

  const preferred = safeFileUrl(job.preview_url);
  const previews = files.filter(isPreviewFile);
  if (preferred && !previews.some((file) => file.url.href === preferred.href)) {
    const matchingFile = files.find((file) => file.url.href === preferred.href);
    previews.unshift(matchingFile || { url: preferred, kind: "", label: "生成模型", looping });
  }
  previewChoices.replaceChildren();
  previewChoices.hidden = previews.length < 2;
  if (!previews.length) {
    setPreviewMessage("生成完成", files.length ? "可從下方下載結果。" : "這次工作沒有可下載的檔案。");
    return;
  }
  const buttons = [];
  for (const file of previews) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiet-button";
    button.textContent = file.label;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      if (activePreview?.url.href !== file.url.href) previewFile(file, button);
    });
    previewChoices.append(button);
    buttons.push(button);
  }
  const preferredIndex = preferred && previews.findIndex((file) => file.url.href === preferred.href);
  const selectedIndex = typeof preferredIndex === "number" && preferredIndex >= 0 ? preferredIndex : 0;
  previewFile(previews[selectedIndex], buttons[selectedIndex]);
}

const delay = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

const savedStages = {
  input: "已儲存來源", shape: "已生成幾何", paint: "已生成貼圖", export: "已匯出檔案",
};

function savedTime(value) {
  const timestamp = Number.isFinite(value) && value < 1e12 ? value * 1000 : value;
  if (typeof timestamp !== "string" && !Number.isFinite(timestamp)) return "";
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" });
}

async function refreshResumable() {
  const version = ++resumeListRequest;
  const region = byId("resumable");
  const status = byId("resume-status");
  try {
    const response = await requestJson("resumable", {
      headers: sessionHeaders, signal: AbortSignal.timeout(8000),
    });
    if (version !== resumeListRequest) return;
    resumeList.replaceChildren();
    for (const job of Array.isArray(response.jobs) ? response.jobs : []) {
      if (!/^[a-f\d]{32}$/i.test(job?.id) || !Object.hasOwn(savedStages, job?.stage)) continue;
      const item = document.createElement("li");
      const label = document.createElement("div");
      const name = document.createElement("strong");
      const stage = document.createElement("span");
      const button = document.createElement("button");
      name.textContent = typeof job.name === "string" && job.name.trim() ? job.name : "生成工作";
      const date = savedTime(job.updated_at);
      stage.textContent = savedStages[job.stage] + (date ? " · " + date : "");
      button.type = "button";
      button.className = "quiet-button";
      button.textContent = "繼續";
      button.setAttribute("aria-label", "繼續 " + name.textContent);
      button.addEventListener("click", () => resumeJob(job.id));
      label.append(name, stage);
      item.append(label, button);
      resumeList.append(item);
    }
    status.hidden = !resuming;
    region.hidden = !resumeList.childElementCount;
  } catch (error) {
    if (version !== resumeListRequest) return;
    resumeList.replaceChildren();
    region.hidden = false;
    status.hidden = false;
    setText(status, error?.message || "暫時無法取得待續跑工作。");
  }
  syncActions();
}

byId("resume-refresh").addEventListener("click", () => {
  setText(byId("resume-status"), "正在確認已儲存進度");
  byId("resume-status").hidden = false;
  void refreshResumable();
});

async function resumeJob(id) {
  if (busy) return;
  resuming = true;
  byId("resume-status").hidden = false;
  setBusy(true, "正在接續工作");
  setProgress("讀取已儲存進度");
  if (!activePreview) setPreviewMessage("正在接續工作", "完成後可在此預覽並下載檔案。");
  await runJob("jobs/" + encodeURIComponent(id) + "/resume", { method: "POST", headers: sessionHeaders });
}

async function followJob(initialJob, isRepair) {
  let job = initialJob;
  let failedPolls = 0;
  for (;;) {
    if (job.status === "complete") return job;
    if (job.status === "error") {
      throw Error(job.error || (isRepair ? "Colab 無法完成這次修復。" : "Colab 無法完成這次生成。"));
    }
    if (job.status !== "queued" && job.status !== "running") {
      throw Error("Colab 後端回傳了無法識別的工作狀態。");
    }
    if (typeof job.id !== "string" || !job.id) throw Error("Colab 後端未提供工作識別碼。");
    const fallback = job.status === "queued" ? "已加入佇列" : isRepair ? "正在修復模型" : "正在生成模型";
    const stage = typeof job.stage === "string" ? job.stage.trim() : "";
    const stageLabel = Object.hasOwn(stageNames, stage) ? stageNames[stage] : stage;
    setProgress(stageLabel || fallback, job.progress);
    setText(generate, fallback);
    let nextJob = null;
    while (!nextJob) {
      await delay(failedPolls ? 3500 : 1500);
      try {
        nextJob = await requestJson("jobs/" + encodeURIComponent(job.id), { signal: AbortSignal.timeout(10_000) });
        failedPolls = 0;
      } catch (error) {
        if ([401, 403, 404, 410].includes(error.status)) throw error;
        failedPolls += 1;
        if (failedPolls >= 5) throw Error("Colab 連線中斷。重新開啟工作臺後，可從待續跑工作接續。");
        setProgress("Colab 連線暫時中斷，正在重新連線", job.progress);
        setText(generate, "正在重新連線");
      }
    }
    job = nextJob;
  }
}

async function runJob(path, options, isRepair = false) {
  byId("result-link").hidden = true;
  setJobError("");
  let completed = false;
  try {
    const entered = await requestJson(path, options);
    if (byId("connection").dataset.state !== "ready") {
      setText(byId("connection-text"), "Colab 已連線");
      byId("connection").dataset.state = "ready";
    }
    const result = await followJob(entered, isRepair);
    setProgress(result.stage || (isRepair ? "修復完成" : "生成完成"), 100);
    renderResults(result);
    byId("result-link").hidden = false;
    completed = true;
    if (resuming) byId("results-title").focus();
  } catch (error) {
    byId("job-progress").hidden = true;
    if (!activePreview) setPreviewMessage("工作未完成", "可調整來源或設定後再次送出。");
    byId("result-link").hidden = byId("downloads").hidden;
    setJobError(error.message);
    if (resuming) {
      setText(byId("resume-status"), error.message);
      byId("resume-status").hidden = false;
    }
  } finally {
    const keepResumeError = resuming && !completed;
    resuming = false;
    setBusy(false, actionText(completed));
    await refreshResumable();
    if (keepResumeError && !byId("resumable").hidden) byId("resume-status").hidden = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || hasResourceBlock()) return;
  const mode = entryMode();
  const isImage = mode === "image";
  const isRepair = mode === "repair";
  const source = isRepair ? repairSource : null;
  const input = isImage ? imageInput : modelInput;
  const file = input.files?.[0];
  if (!source && (!file || !input.validity.valid)) {
    if (!file) {
      if (isImage) imageError("請先選擇一張圖片。");
      else modelError(isRepair ? "請先選擇要修復的 GLB。" : "請先選擇一個未綁骨的 GLB。");
    }
    input.focus();
    return;
  }
  if (!isImage && !source) {
    const limit = isRepair ? repairLimit : modelLimit;
    setBusy(true, "正在檢查 GLB");
    if (!/\.glb$/i.test(file.name) || file.size > limit * 1024 ** 2 ||
        !(await validGlbHeader(file))) {
      modelError("請選擇格式完整、" + limit + " MB 以內的 GLB。");
      setBusy(false, actionText());
      input.focus();
      return;
    }
  }
  setBusy(true, "正在檢查資源");
  const resources = await refreshPreflight();
  if (resources?.allowed === false) {
    setBusy(false, actionText());
    return;
  }

  const body = new FormData();
  if (source) {
    body.append("source_job_id", source.jobId);
    body.append("source_file", source.name);
  } else {
    body.append(isImage ? "image" : "model", file);
  }
  if (isRepair) {
    body.append("provider", repairProvider.value);
  } else {
    const output = purpose();
    const hasAnimation = output !== "print";
    const template = hasAnimation ? rigType.value : "humanoid";
    body.append("purpose", output);
    body.append("rig_type", template);
    body.append("motion", hasAnimation ? motion.value : "idle");
    body.append("hair", hasAnimation && template === "humanoid" ? byId("hair").value : "standard");
    if (isImage) {
      body.append("preset", preset.value);
      body.append("steps", steps.value);
      body.append("octree", byId("octree").value);
      if (byId("seed").value) body.append("seed", byId("seed").value);
      body.append("print_height_mm", output === "animation" ? "100" : printHeight.value);
      const texturing = hasAnimation && pbr.checked;
      body.append("pbr", String(texturing));
      if (texturing) {
        body.append("paint_faces", byId("paint-faces").value);
        body.append("matte", String(byId("matte").checked));
      }
    }
  }

  if (!isRepair || !activePreview) {
    clearPreview();
    previewChoices.hidden = true;
    byId("downloads").hidden = true;
    renderRepairSummary(null);
    renderQualitySummary(null);
    const message = isRepair ? "正在檢查模型" : isImage ? "正在生成模型" : "正在綁定骨架";
    setPreviewMessage(message, "完成後可在此預覽並下載檔案。");
  }
  setProgress(source ? "正在送出模型" : isImage ? "正在上傳圖片" : "正在上傳 GLB");
  setBusy(true, source ? "正在送出" : "正在上傳");
  await runJob(isRepair ? "repairs" : "jobs", { method: "POST", headers: sessionHeaders, body }, isRepair);
});

window.addEventListener("pagehide", () => {
  resourceRequest?.abort();
  if (imageObjectUrl) URL.revokeObjectURL(imageObjectUrl);
});
window.addEventListener("pageshow", (event) => {
  if (!event.persisted || busy) return;
  readImage();
  void refreshPreflight();
  void refreshResumable();
});

syncControls();
setText(generate, actionText());
refreshHealth();
void refreshPreflight();
void refreshResumable();
