const I18N = {
  tr: {
    install: "Yükle",
    slogan: "Küçük ama net bir soru modeli",
    reset: "Temizle",
    placeholder: "Bir soru yazın...",
    emptyTitle: "Nasıl yardımcı olabilirim?",
    emptyDesc: "Evet, hayır veya bilmiyorum olarak sınıflandırmak için bir soru yazın. Ayrıca matematiksel hesaplamalar ve birim dönüşümleri de yapabilirsiniz.",
    capabilitiesTitle: "AI ile neler yapabilirsin?",
    capabilities: [
      ["Mantık ve karar", "Bir soruyu evet, hayır veya belirsiz olarak değerlendirir.", "Yağmur yağıyorsa piknik yapılır mı?"],
      ["Matematik", "Denklem, yüzde ve temel hesaplamaları adım adım çözer.", "2x + 3 = 7"],
      ["Karşılaştırma", "İki durumu verilen bilgilere göre karşılaştırır.", "Hangisi daha hızlı: tren mi, bisiklet mi?"],
      ["Dil ve metin", "Kısa metinleri analiz eder, kelime ve harf bilgilerini bulur.", "Bu cümlede kaç kelime var?"]
    ],
    chips: [
      "Hava güzel mi?", "Telefonun yok mu?", "2+2 = 4 midir?", "2x + 3 = 7", "What time is it?",
      "x^2 - 5x + 6 = 0", "150'nin yüzde 20'si?", "Is the server still down?", "Saat kaç?", "cos(0) = 0 mi"
    ],
    memoryEmpty: "Hafıza boş.",
    memoryTitle: "Son konuşmalar:",
    helpTitle: "Komutlar:",
    statusTitle: "birdil durumu:",
    commandHelp: "/help yardımı gösterir; /status model durumunu; /memory son konuşmaları; /reset hafızayı temizler; /settings ayarları açar ve /settings <no> <değer> ayarı değiştirir; /copy answer|question|both panoya kopyalar.",
    statusDevice: "Cihaz",
    statusVersion: "Sürüm",
    statusModel: "Model",
    statusMemory: "Hafıza",
    statusTokenizer: "Tokenizer uzunluğu",
    commandError: "Bilinmeyen komut. Komutları görmek için /help yazın.",
    settings: "Ayarlar",
    showDist: "Olasılık dağılımı",
    forcePrediction: "AI tahminini zorla",
    persistentMemory: "Kalıcı hafıza",
    webResearch: "Web araştırma",
    autoCopy: "Otomatik kopyala",
    webResults: "Web araştırma sonuçları",
    webNoResults: "Web araması sonuç bulamadı.",
    details: "Ayrıntılar",
    thinking: "Düşünüyor",
    uncertainty: "Belirsizlik",
    questionType: "Soru türü",
    mathAnswer: "Matematik cevabı",
    resultAnswer: "Yanıt",
    copyTitle: "Kopyala",
    copyQuestion: "Soru",
    copyAnswer: "Cevap",
    clipboardOk: "Panoya kopyalandı.",
    clipboardFail: "Pano kullanılamıyor veya kopyalanacak metin yok.",
    copyUsage: "Kullanım: /copy answer|question|both",
    invalidSetting: "Geçersiz ayar numarası.",
    invalidValue: "Geçersiz değer.",
    invalidLanguage: "Geçersiz dil. Kullan: tr veya en",
    deviceLocked: "Cihaz sunucu tarafından belirlenir, web arayüzünden değiştirilemez.",
    confidenceRange: "Güven 0 ile 1 arasında olmalı.",
    memoryMin: "Hafıza boyutu en az 1 olmalı.",
    boolError: "Değer true veya false olmalı.",
    settingShowDist: "Olasılık dağılımı",
    settingMinConf: "Minimum güven",
    settingMaxMemory: "Hafıza boyutu",
    settingLanguage: "Dil",
    settingForcePrediction: "Zorunlu AI tahmini",
    settingWebResearch: "Web araştırma",
    settingAutoCopy: "Cevabı otomatik kopyala",
    settingPersistentMemory: "Kalıcı hafıza",
    minConf: "Min. güven eşiği",
    maxMem: "Saklanacak son mesaj sayısı",
    lang: "Dil",
    version: "Sürüm",
    disclaimer: "Bilgiler hatalı olabilir; yanıtlar yalnızca tahmin amaçlıdır.",
    save: "Kaydet",
    saved: "Kaydedildi",
    cleared: "Hafıza temizlendi",
    conf: "güven",
    copy: "Kopyala",
    feedbackPositive: "Yanıt faydalı",
    feedbackNegative: "Yanıt faydalı değil",
    feedbackSaved: "Geri bildirimin kaydedildi",
    feedbackRecorded: "Geri bildirim: kaydedildi",
    feedbackTotals: "👍 {positive}% · 👎 {negative}%",
    sourceHigh: "Güvenilir kaynak",
    sourceOfficial: "Resmi alan adı",
    sourceReference: "Referans kaynak",
    sourceUnknown: "Kaynak güveni bilinmiyor",
    publishedYear: "Yıl",
    sourceScoreNote: "Alan adı ve tarih bilgisinden hesaplanır; doğruluk yüzdesi değildir.",
    feedbackWarning: "Bu geri bildirim model tahminiyle çelişiyor; lütfen cevabı ayrıca doğrulayın.",
    copied: "Kopyalandı",
    wordCount: "Kelime bilgisi",
    lowConf: "Düşük güven (eşik altı)",
    forced: "AI tahmini zorlandı",
    estimate: "Hesaplanan sonuç",
    calculation: "Hesaplama / karşılaştırma",
    yesNo: "Evet / Hayır cevabı",
    letterCount: "Harf sayısı",
    countedLetters: "Sayılan harfler",
    requestedPosition: "İstenen sıra",
    valueDetails: "Değerler",
    vowels: "Sesli harf",
    consonants: "Ünsüz harf",
    "sesli harf": "Sesli harf",
    "ünsüz harf": "Ünsüz harf",
    harf: "Harf",
    offline: "Çevrimdışısınız — yanıtlar için bağlantı gerekli."
  },
  en: {
    install: "Install",
    slogan: "A small, sharp question model",
    reset: "Clear",
    placeholder: "Ask a question...",
    emptyTitle: "What would you like to ask?",
    emptyDesc: "Enter a question to classify it as yes, no, or unsure. You can also do math calculations and unit conversions.",
    capabilitiesTitle: "What can AI help you think through?",
    capabilities: [
      ["Logic and decisions", "Evaluates a question as yes, no, or unsure.", "If it rains, should we have a picnic?"],
      ["Math", "Solves equations, percentages, and basic calculations.", "2x + 3 = 7"],
      ["Comparisons", "Compares two situations using the information provided.", "Which is faster: a train or a bicycle?"],
      ["Language and text", "Analyzes short text and counts words or letters.", "How many words are in this sentence?"]
    ],
    chips: [
      "Is the weather nice?", "Do you not have a phone?", "Is 2+2 equal to 4?", "What is 20 percent of 150?", "Saat kaç?",
      "x^2 - 5x + 6 = 0", "2 km kaç metre?", "Is the meeting still on?", "What time is it?", "cos(0) = 0?"
    ],
    memoryEmpty: "Memory is empty.",
    memoryTitle: "Recent conversations:",
    helpTitle: "Commands:",
    statusTitle: "birdil status:",
    commandHelp: "/help shows commands; /status shows model status; /memory shows recent conversations; /reset clears memory; /settings opens settings and /settings <no> <value> changes a setting; /copy answer|question|both copies to clipboard.",
    statusDevice: "Device",
    statusVersion: "Version",
    statusModel: "Model",
    statusMemory: "Memory",
    statusTokenizer: "Tokenizer length",
    commandError: "Unknown command. Type /help to see commands.",
    settings: "Settings",
    showDist: "Show distribution",
    forcePrediction: "Force AI prediction",
    persistentMemory: "Persistent memory",
    webResearch: "Web research (when unsure)",
    autoCopy: "Auto-copy",
    webResults: "Web research results",
    webNoResults: "Web search returned no results.",
    details: "Details",
    thinking: "Thinking",
    uncertainty: "Uncertainty",
    questionType: "Question type",
    mathAnswer: "Math answer",
    resultAnswer: "Result",
    copyTitle: "Copy",
    copyQuestion: "Question",
    copyAnswer: "Answer",
    clipboardOk: "Copied to clipboard.",
    clipboardFail: "Clipboard unavailable or nothing to copy.",
    copyUsage: "Usage: /copy answer|question|both",
    invalidSetting: "Invalid setting number.",
    invalidValue: "Invalid value.",
    invalidLanguage: "Invalid language. Use tr or en",
    deviceLocked: "The device is set by the server and cannot be changed from the web UI.",
    confidenceRange: "Confidence must be between 0 and 1.",
    memoryMin: "Memory size must be at least 1.",
    boolError: "Value must be true or false.",
    settingShowDist: "Show distribution",
    settingMinConf: "Min confidence",
    settingMaxMemory: "Memory size",
    settingLanguage: "Language",
    settingForcePrediction: "Forced AI prediction",
    settingWebResearch: "Web research",
    settingAutoCopy: "Auto-copy answer",
    settingPersistentMemory: "Persistent memory",
    minConf: "Min. confidence",
    maxMem: "Number of recent messages to keep",
    lang: "Language",
    version: "Version",
    disclaimer: "Information may be incorrect; answers are for estimation only.",
    save: "Save",
    saved: "Saved",
    cleared: "Memory cleared",
    conf: "confidence",
    copy: "Copy",
    feedbackPositive: "Helpful answer",
    feedbackNegative: "Not helpful",
    feedbackSaved: "Feedback saved",
    feedbackRecorded: "Feedback: recorded",
    feedbackTotals: "👍 {positive}% · 👎 {negative}%",
    sourceHigh: "Trusted source",
    sourceOfficial: "Official domain",
    sourceReference: "Reference domain",
    sourceUnknown: "Source reliability unknown",
    publishedYear: "Year",
    sourceScoreNote: "Estimated from domain type and date; not a factual accuracy percentage.",
    feedbackWarning: "This feedback conflicts with the model prediction; please verify the answer.",
    copied: "Copied",
    wordCount: "Word details",
    lowConf: "Low confidence (below threshold)",
    forced: "AI prediction was forced",
    estimate: "Calculated result",
    calculation: "Calculation / comparison",
    yesNo: "Yes / No answer",
    letterCount: "Letter count",
    countedLetters: "Counted letters",
    requestedPosition: "Requested position",
    valueDetails: "Values",
    vowels: "Vowels",
    consonants: "Consonants",
    letters: "Letters",
    vowel: "Vowels",
    consonant: "Consonants",
    offline: "You are offline — a connection is required for answers."
  }
};

let currentSettings = { show_distribution: true, min_confidence: 0.5, max_memory: 10, language: "tr" };
let installPrompt = null;

// Per-browser session id: the server keeps a private conversation memory
// (and pending math state) per id, so sessions never share memory.
let SESSION_ID = "";
try {
  SESSION_ID = localStorage.getItem("birdil_session_id") || "";
  if (!SESSION_ID) {
    SESSION_ID = (crypto.randomUUID ? crypto.randomUUID()
      : "s" + Date.now().toString(36) + Math.random().toString(36).slice(2));
    localStorage.setItem("birdil_session_id", SESSION_ID);
  }
} catch (e) {
  SESSION_ID = "s" + Date.now().toString(36) + Math.random().toString(36).slice(2);
}

function apiFetch(path, options) {
  options = options || {};
  options.headers = Object.assign({}, options.headers,
    { "X-Session-Id": SESSION_ID });
  return fetch(path, options);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (e2) {
      return false;
    }
  }
}
let questionHistory = [];
let historyIndex = 0;
let draftQuestion = "";
let lastQuestion = "";
let lastAnswer = "";

const messagesEl = document.getElementById("messages");
const streamEl = document.getElementById("stream");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const installBtn = document.getElementById("installBtn");
const themeBtn = document.getElementById("themeBtn");
const settingsPanel = document.getElementById("settingsPanel");
const toggleSettingsBtn = document.getElementById("toggleSettingsBtn");
const forcePredictionEl = document.getElementById("forcePrediction");
const persistentMemoryEl = document.getElementById("persistentMemory");
const webResearchEl = document.getElementById("webResearch");
const autoCopyEl = document.getElementById("autoCopy");
const minConfEl = document.getElementById("minConf");
const minConfValEl = document.getElementById("minConfVal");
const maxMemEl = document.getElementById("maxMem");
const langSelEl = document.getElementById("langSel");
const statusMsgEl = document.getElementById("statusMsg");

// Theme persistence
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("birdil_theme", theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "dark" ? "#09090b" : "#fafafa");
  const icon = document.getElementById("themeIcon");
  if (theme === "dark") {
    icon.innerHTML = '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>';
  } else {
    icon.innerHTML = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
  }
}
applyTheme(localStorage.getItem("birdil_theme") || "light");
themeBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "dark" ? "light" : "dark");
});

// Settings toggle
toggleSettingsBtn.addEventListener("click", () => {
  settingsPanel.classList.toggle("hidden");
});
if (window.innerWidth <= 780) settingsPanel.classList.add("hidden");

function renderEmptyState() {
  const t = I18N[currentSettings.language] || I18N.tr;
  streamEl.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "empty";
  wrap.id = "emptyHint";
  wrap.innerHTML = `<h2>${t.emptyTitle}</h2><p>${t.emptyDesc}</p><div class="capabilities"><div class="capability-title">${t.capabilitiesTitle}</div></div><div class="chips"></div>`;
  const capabilitiesEl = wrap.querySelector(".capabilities");
  t.capabilities.forEach(([title, description, question]) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "capability-card";
    card.innerHTML = `<strong>${title}</strong><span>${description}</span>`;
    card.title = question;
    card.addEventListener("click", () => submitQuestion(question));
    capabilitiesEl.appendChild(card);
  });
  const chipsEl = wrap.querySelector(".chips");
  t.chips.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => submitQuestion(q));
    chipsEl.appendChild(b);
  });
  streamEl.appendChild(wrap);
}

function applyLang(lang) {
  const t = I18N[lang] || I18N.tr;
  document.getElementById("resetBtnText").textContent = t.reset;
  document.getElementById("brandSlogan").textContent = t.slogan;
  document.getElementById("installBtnText").textContent = t.install;
  questionInput.placeholder = t.placeholder;
  document.getElementById("settingsTitle").textContent = t.settings;
  document.getElementById("lblForcePrediction").textContent = t.forcePrediction;
  document.getElementById("lblPersistentMemory").textContent = t.persistentMemory;
  document.getElementById("lblWebResearch").textContent = t.webResearch;
  document.getElementById("lblAutoCopy").textContent = t.autoCopy;
  document.getElementById("lblMinConf").textContent = t.minConf;
  document.getElementById("lblMaxMem").textContent = t.maxMem;
  document.getElementById("lblLang").textContent = t.lang;
  document.getElementById("lblVersion").textContent = t.version;
  document.getElementById("composerNote").textContent = t.disclaimer;
  document.getElementById("saveBtnText").textContent = t.save;
  statusMsgEl.style.color = "";
  if (document.getElementById("emptyHint")) renderEmptyState();
}

function addUserMessage(text) {
  const empty = document.getElementById("emptyHint");
  if (empty) empty.remove();
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row user";
  const bubble = document.createElement("div");
  bubble.className = "bubble-user answer-copyable";
  bubble.title = t.copy;
  bubble.addEventListener("click", async () => {
    if (await copyText(text)) {
      bubble.classList.add("copied");
      setTimeout(() => bubble.classList.remove("copied"), 1500);
    }
  });
  bubble.textContent = text;
  row.appendChild(bubble);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    if (await copyText(text)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  // The message bubble itself is the copy target.

  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderWebResults(card, data) {
  const t = I18N[currentSettings.language] || I18N.tr;
  if (!Array.isArray(data.web_results) || !data.web_results.length) return;
  const box = document.createElement("details");
  box.className = "web-results";
  box.open = persistentPanelOpen("web", false);
  rememberPanelState("web", box);
  const cap = document.createElement("summary");
  cap.className = "meta";
  cap.textContent = t.webResults;
  box.appendChild(cap);
  const body = document.createElement("div");
  body.className = "web-results-body";
  box.appendChild(body);
  data.web_results.forEach((item) => {
    const link = document.createElement("a");
    link.className = "wr-title";
    link.href = item.url || "#";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = item.title || item.url || "";
    body.appendChild(link);
    if (item.snippet) {
      const snip = document.createElement("div");
      snip.className = "wr-snippet";
      snip.textContent = item.snippet;
      body.appendChild(snip);
    }
    if (item.url) {
      const url = document.createElement("div");
      url.className = "wr-url";
      url.textContent = item.url;
      body.appendChild(url);
    }
    if (item.source_reliability || item.published_year) {
      const meta = document.createElement("div");
      meta.className = "wr-url";
      let reliability = `? ${t.sourceUnknown}`;
      if (item.source_reliability === "official_domain") {
        reliability = `✓ ${t.sourceOfficial}`;
      } else if (item.source_reliability === "reference_domain") {
        reliability = `✓ ${t.sourceReference}`;
      }
      meta.textContent = reliability
        + (item.published_year ? ` · ${t.publishedYear}: ${item.published_year}` : "")
        + ` (${t.sourceScoreNote})`;
      meta.title = t.sourceScoreNote;
      body.appendChild(meta);
    }
  });
  card.appendChild(box);
}

function addBotMessage(data) {
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";

  const card = document.createElement("div");
  card.className = "answer";

  const head = document.createElement("div");
  head.className = "answer-head";

  const confidence = Number(data.confidence);
  const tokensPerSec = Number(data.tokens_per_sec);
  // A solved math expression is a calculated result, not an unsure class.
  // Do not show the classifier's fallback label ("Bilmiyorum") beside it.
  const labelText = data.answer_is_result ? "" : (data.display_label || data.label || "");
  const mainText = data.answer || labelText;
  const sameLabel = labelText.toLowerCase() === mainText.toLowerCase();

  if (!sameLabel && labelText) {
    const verdict = document.createElement("span");
    verdict.className = `verdict verdict-${data.label_id}`;
    verdict.innerHTML = `<span class="dot"></span>`;
    verdict.appendChild(document.createTextNode(labelText));
    head.appendChild(verdict);
  }

  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = `${(Number.isFinite(confidence) ? confidence : 0).toFixed(2)} ${t.conf} · ${(Number.isFinite(tokensPerSec) ? tokensPerSec : 0).toFixed(0)} tok/s`;
  // Math/text solvers are deterministic and do not consume model tokens;
  // avoid displaying the misleading "1.00 confidence · 0 tok/s" metadata.
  const deterministicResult = (data.math || data.text_result || data.answer_type === "text"
    || data.label_id === 2)
    && confidence === 1 && tokensPerSec === 0;
  if (!deterministicResult) head.appendChild(meta);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    if (await copyText(mainText)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  card.appendChild(head);

  if (mainText) {
    const main = document.createElement("p");
    main.className = `answer-main verdict-text-${data.label_id} answer-copyable`;
    main.textContent = mainText;
    main.title = t.copy;
    main.setAttribute("role", "button");
    main.setAttribute("tabindex", "0");
    const copyAnswer = async () => {
      if (await copyText(main.textContent)) {
        main.classList.add("copied");
        setTimeout(() => main.classList.remove("copied"), 1500);
      }
    };
    main.addEventListener("click", copyAnswer);
    main.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        copyAnswer();
      }
    });
    card.appendChild(main);
  }

  const addNote = (text, cls) => {
    const note = document.createElement("div");
    note.className = `answer-note${cls ? " " + cls : ""}`;
    note.textContent = text;
    card.appendChild(note);
  };

  if (data.error) addNote(data.error, "warn");
  if (data.yes_no_answer) addNote(`${t.yesNo}: ${data.yes_no_answer}`);
  if (data.below_threshold) addNote(t.lowConf, "warn");
  if (data.forced_prediction) addNote(t.forced, "warn");
  if (data.conflict_reason) addNote(data.conflict_reason, "warn");

  const detailNodes = [];
  const addDetail = (text, cls) => {
    const el = document.createElement("div");
    el.className = cls || "meta";
    el.textContent = text;
    detailNodes.push(el);
  };

  if (data.math && data.reason && (!data.math_result || data.reason !== data.answer)) {
    addDetail(`${t.calculation}: ${data.reason}`);
  }
  if (data.details && Object.keys(data.details).length) {
    const detailParts = [];
    if (data.details.formula) {
      detailParts.push(data.details.formula);
    }
    if (data.details.letter_count !== undefined) {
      detailParts.push(`${t.letterCount}: ${data.details.letter_count}`);
    }
    if (data.details.counted_letters) {
      detailParts.push(`${t.countedLetters}: ${data.details.counted_letters.join(" ")}`);
    }
    if (data.details.count !== undefined && data.details.kind) {
      detailParts.push(`${t[data.details.kind] || data.details.kind}: ${data.details.count}`);
    }
    if (data.details.requested_index !== undefined) {
      detailParts.push(`${t.requestedPosition}: ${data.details.requested_index}`);
    }
    if (data.details.source_value !== undefined) {
      detailParts.push(`${t.valueDetails}: ${data.details.source_value} ${data.details.source_unit} → ${data.details.converted_value} ${data.details.target_unit}`);
    }
    if (detailParts.length) addDetail(detailParts.join(" · "));
  }
  if (data.text_result && data.details && data.details.word) {
    const parts = [`${t.wordCount}: ${data.details.word}`];
    if (data.details.letter_count !== undefined) {
      parts.push(`${t.letterCount}: ${data.details.letter_count}`);
    }
    if (data.details.counted_letters) {
      parts.push(`${t.countedLetters}: ${data.details.counted_letters.join(" ")}`);
    }
    if (data.details.count !== undefined && data.details.kind) {
      parts.push(`${t[data.details.kind] || data.details.kind}: ${data.details.count}`);
    }
    if (data.details.requested_index !== undefined) {
      parts.push(`${t.requestedPosition}: ${data.details.requested_index}`);
    }
    addDetail(parts.join(" · "));
  }
  if (data.uncertainty_reason) addDetail(`${t.uncertainty}: ${data.uncertainty_reason}`);
  if (data.question_type) addDetail(`${t.questionType}: ${data.question_type}`);
  if (data.feedback_totals && data.feedback_totals.total) {
    const totals = data.feedback_totals;
    const positive = Math.round(totals.positive * 100 / totals.total);
    const negative = Math.round(totals.negative * 100 / totals.total);
    addDetail(t.feedbackTotals.replace("{positive}", positive)
      .replace("{negative}", negative));
  }

  if (data.probs && data.probs.length) {
    const dist = document.createElement("div");
    dist.className = "dist";
    data.probs.forEach((p) => {
      const barRow = document.createElement("div");
      barRow.className = "bar-row";
      const name = document.createElement("span");
      const localizedNames = currentSettings.language === "en"
        ? ["Yes", "No", "Unsure"]
        : ["Evet", "Hayır", "Bilmiyorum"];
      name.textContent = localizedNames[Number(p.id)] || p.name;
      const pct = document.createElement("span");
      pct.className = "pct";
      pct.textContent = `${(p.prob * 100).toFixed(0)}%`;
      barRow.append(name, pct);
      dist.appendChild(barRow);
    });
    detailNodes.push(dist);
  }

  if (detailNodes.length) {
    const details = document.createElement("details");
    details.className = "answer-details";
    // Show response details by default so the explanation/distribution is
    // immediately visible; users can still collapse it with the summary.
    details.open = persistentPanelOpen("details", true);
    rememberPanelState("details", details);
    const summary = document.createElement("summary");
    summary.textContent = t.details;
    details.appendChild(summary);
    const body = document.createElement("div");
    body.className = "answer-details-body";
    detailNodes.forEach((node) => body.appendChild(node));
    details.appendChild(body);
    card.appendChild(details);
  }

  renderWebResults(card, data);

  const feedback = document.createElement("div");
  feedback.className = "answer-feedback";
  [
    ["positive", "👍", t.feedbackPositive],
    ["negative", "👎", t.feedbackNegative]
  ].forEach(([rating, icon, title]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "feedback-btn";
    button.textContent = icon;
    button.title = title;
    button.setAttribute("aria-label", title);
    button.addEventListener("click", async () => {
      try {
        const response = await apiFetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            rating, question: data.question || "", answer: mainText,
            label: data.label || data.display_label || "",
            model_confidence: data.confidence,
            model_label_id: data.label_id
          })
        });
        if (!response.ok) throw new Error("feedback failed");
        const feedbackResult = await response.json();
        feedback.querySelectorAll("button").forEach((item) => item.disabled = true);
        button.classList.add("selected");
        button.title = t.feedbackSaved;
        const feedbackDetail = document.createElement("div");
        feedbackDetail.className = "meta feedback-detail";
        feedbackDetail.textContent = `${t.feedbackRecorded} (${rating === "positive" ? "👍" : "👎"})`;
        const detailBody = card.querySelector(".answer-details-body");
        if (detailBody) {
          detailBody.appendChild(feedbackDetail);
        } else {
          const details = document.createElement("details");
          details.className = "answer-details";
          details.open = true;
          const summary = document.createElement("summary");
          summary.textContent = t.details;
          const body = document.createElement("div");
          body.className = "answer-details-body";
          body.appendChild(feedbackDetail);
          details.append(summary, body);
          card.appendChild(details);
        }
        if (feedbackResult.totals && feedbackResult.totals.total) {
          const totals = feedbackResult.totals;
          const positive = Math.round(totals.positive * 100 / totals.total);
          const negative = Math.round(totals.negative * 100 / totals.total);
          const totalsDetail = document.createElement("div");
          totalsDetail.className = "meta feedback-detail";
          totalsDetail.textContent = t.feedbackTotals
            .replace("{positive}", positive).replace("{negative}", negative);
          const body = card.querySelector(".answer-details-body");
          if (body) body.appendChild(totalsDetail);
        }
        if (feedbackResult.warning) {
          const warning = document.createElement("div");
          warning.className = "answer-note warn feedback-warning";
          warning.textContent = t.feedbackWarning;
          feedback.after(warning);
        }
      } catch (error) { console.error("Feedback failed:", error); }
    });
    feedback.appendChild(button);
  });
  const answerParagraph = card.querySelector(".answer-main");
  if (answerParagraph) answerParagraph.after(feedback);
  else head.appendChild(feedback);

  row.appendChild(card);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return card;
}

async function pollWebResearch(jobId, card, mainEl, displayLabel) {
  const t = I18N[currentSettings.language] || I18N.tr;
  for (let i = 0; i < 30; i++) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    try {
      const res = await apiFetch("/api/web_research?job_id=" + encodeURIComponent(jobId));
      if (!res.ok) return;
      const data = await res.json();
      if (!data.done) continue;
      renderWebResults(card, { web_results: data.results });
      if (data.answer && mainEl && displayLabel) {
        mainEl.textContent = data.answer;
        lastAnswer = data.answer;
        if (currentSettings.auto_copy) copyText(data.answer);
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return;
    } catch (error) {
      console.error("Web research poll failed:", error);
      return;
    }
  }
}

function addInfoMessage(title, lines) {
  const empty = document.getElementById("emptyHint");
  if (empty) empty.remove();
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";
  const card = document.createElement("div");
  card.className = "answer";
  const head = document.createElement("div");
  head.className = "answer-head";
  const heading = document.createElement("strong");
  heading.textContent = title;
  head.appendChild(heading);
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    const text = [title, ...lines].join("\n");
    if (await copyText(text)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  head.appendChild(copyBtn);
  card.appendChild(head);
  for (const line of lines) {
    const p = document.createElement("p");
    p.textContent = line;
    card.appendChild(p);
  }
  row.appendChild(card);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function parseBoolSetting(value) {
  const v = String(value).toLowerCase();
  if (["true", "1", "yes", "evet", "on"].includes(v)) return true;
  if (["false", "0", "no", "hayır", "off"].includes(v)) return false;
  return null;
}

function persistentPanelOpen(key, fallback) {
  try {
    const value = localStorage.getItem(`birdil_panel_${key}`);
    return value === null ? fallback : value === "1";
  } catch (_) { return fallback; }
}

function rememberPanelState(key, element) {
  element.addEventListener("toggle", () => {
    try { localStorage.setItem(`birdil_panel_${key}`, element.open ? "1" : "0"); }
    catch (_) {}
  });
}

function syncSettingsUI(data) {
  currentSettings = data;
  forcePredictionEl.checked = !!data.force_prediction;
  persistentMemoryEl.checked = !!data.persistent_memory;
  webResearchEl.checked = !!data.web_research;
  autoCopyEl.checked = !!data.auto_copy;
  minConfEl.value = data.min_confidence;
  minConfValEl.textContent = Number(data.min_confidence).toFixed(2);
  maxMemEl.value = data.max_memory;
  langSelEl.value = data.language;
  applyLang(data.language);
}

async function applySettingCommand(idxText, rawValue, t) {
  const idx = parseInt(idxText, 10);
  const value = String(rawValue);
  const payload = {};
  let label = "";
  if (!Number.isInteger(idx) || idx < 1 || idx > 8) {
    addInfoMessage(t.settings, [t.invalidSetting]);
    return;
  }
  if (idx === 1) {
    const val = Number(value);
    if (!Number.isFinite(val) || val < 0 || val > 1) {
      addInfoMessage(t.settings, [t.confidenceRange]); return;
    }
    payload.min_confidence = val; label = t.settingMinConf;
  } else if (idx === 2) {
    const val = parseInt(value, 10);
    if (!Number.isInteger(val) || val < 1) {
      addInfoMessage(t.settings, [t.memoryMin]); return;
    }
    payload.max_memory = val; label = t.settingMaxMemory;
  } else if (idx === 3) {
    const v = value.toLowerCase();
    if (!["tr", "en", "turkish", "english", "türkçe", "ingilizce"].includes(v)) {
      addInfoMessage(t.settings, [t.invalidLanguage]); return;
    }
    payload.language = (v === "tr" || v === "turkish" || v === "türkçe") ? "tr" : "en";
    label = t.settingLanguage;
  } else if (idx === 4) {
    addInfoMessage(t.settings, [t.deviceLocked]); return;
  } else {
    const val = parseBoolSetting(value);
    if (val === null) { addInfoMessage(t.settings, [t.boolError]); return; }
    if (idx === 5) { payload.force_prediction = val; label = t.settingForcePrediction; }
    else if (idx === 6) { payload.web_research = val; label = t.settingWebResearch; }
    else if (idx === 7) { payload.auto_copy = val; label = t.settingAutoCopy; }
    else { payload.persistent_memory = val; label = t.settingPersistentMemory; }
  }
  const response = await apiFetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  syncSettingsUI(data);
  const shown = "language" in payload ? data.language
    : "min_confidence" in payload ? data.min_confidence
    : "max_memory" in payload ? data.max_memory
    : Object.values(payload)[0];
  addInfoMessage(t.settings, [`${label}: ${shown}`]);
}

async function handleCommand(text) {
  const parts = text.trim().split(/\s+/);
  const command = parts[0].toLowerCase();
  const t = I18N[currentSettings.language] || I18N.tr;
  if (command === "/help") {
    addInfoMessage(t.helpTitle, [t.commandHelp]);
  } else if (command === "/status") {
    const response = await apiFetch("/api/settings");
    const settings = await response.json();
    if (!response.ok) throw new Error(settings.error || `HTTP ${response.status}`);
    addInfoMessage(t.statusTitle, [
      `${t.statusDevice}: ${settings.device}`,
      `${t.statusVersion}: ${settings.model_version || "-"}`,
      `${t.statusModel}: ${settings.model || "small_lm"}`,
      `${t.statusMemory}: ${settings.memory_size}/${settings.max_memory}`,
      `${t.statusTokenizer}: ${settings.tokenizer_length || "—"}`
    ]);
  } else if (command === "/memory") {
    const response = await apiFetch("/api/memory");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    if (!data.memory.length) {
      addInfoMessage(t.memoryTitle, [t.memoryEmpty]);
    } else {
      addInfoMessage(t.memoryTitle, data.memory.map((entry, index) =>
        `${index + 1}. ${entry.question} → ${entry.answer || entry.label} (${Number(entry.confidence).toFixed(2)})`
      ));
    }
  } else if (command === "/reset") {
    const response = await apiFetch("/api/reset", { method: "POST" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    renderEmptyState();
  } else if (command === "/copy") {
    const which = (parts[1] || "answer").toLowerCase();
    let payload = "";
    if (which === "answer" || which === "cevap") {
      payload = lastAnswer;
    } else if (which === "question" || which === "soru") {
      payload = lastQuestion;
    } else if (which === "both" || which === "ikisi") {
      if (lastQuestion || lastAnswer) {
        payload = `${t.copyQuestion}: ${lastQuestion}\n${t.copyAnswer}: ${lastAnswer}`;
      }
    } else {
      addInfoMessage(t.copyTitle, [t.copyUsage]);
      return;
    }
    if (!payload) {
      addInfoMessage(t.copyTitle, [t.clipboardFail]);
    } else if (await copyText(payload)) {
      addInfoMessage(t.copyTitle, [t.clipboardOk]);
    } else {
      addInfoMessage(t.copyTitle, [t.clipboardFail]);
    }
  } else if (command === "/settings" || command === "/set") {
    if (parts.length >= 3) {
      await applySettingCommand(parts[1], parts.slice(2).join(" "), t);
    } else {
      settingsPanel.classList.remove("hidden");
    }
  } else {
    addInfoMessage(t.helpTitle, [t.commandError]);
  }
}

let isBusy = false;
let loadingRow = null;

function showLoading() {
  if (loadingRow) return;
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.id = "loadingRow";
  row.className = "msg-row bot loading-row";
  const indicator = document.createElement("div");
  indicator.className = "loading-indicator";
  indicator.setAttribute("role", "status");
  indicator.setAttribute("aria-live", "polite");
  const spinner = document.createElement("span");
  spinner.className = "spinner";
  spinner.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.textContent = t.thinking;
  const dots = document.createElement("span");
  dots.className = "dots";
  dots.setAttribute("aria-hidden", "true");
  dots.innerHTML = "<span>.</span><span>.</span><span>.</span>";
  indicator.append(spinner, label, dots);
  row.appendChild(indicator);
  streamEl.appendChild(row);
  loadingRow = row;
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function hideLoading() {
  if (!loadingRow) return;
  const row = loadingRow;
  loadingRow = null;
  row.classList.add("fade-out");
  setTimeout(() => row.remove(), 180);
}

async function submitQuestion(text) {
  const clean = text.trim();
  if (!clean || isBusy) return;
  if (clean.startsWith("/")) {
    isBusy = true;
    questionInput.value = "";
    try {
      await handleCommand(clean);
    } catch (error) {
      console.error("Command failed:", error);
      addInfoMessage("Error", [error.message]);
    } finally {
      isBusy = false;
      questionInput.focus();
    }
    return;
  }
  if (!questionHistory.length || questionHistory[questionHistory.length - 1] !== clean) {
    questionHistory.push(clean);
  }
  historyIndex = questionHistory.length;
  draftQuestion = "";
  questionInput.value = "";
  isBusy = true;
  sendBtn.disabled = true;
  addUserMessage(clean);
  showLoading();
  try {
    const res = await apiFetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const answerText = data.answer || data.display_label || data.label || "";
    lastQuestion = clean;
    lastAnswer = answerText;
    if (currentSettings.auto_copy && answerText) {
      copyText(answerText);
    }
    data.question = clean;
    hideLoading();
    const card = addBotMessage(data);
    if (data.web_job_id) {
      const mainEl = card.querySelector(".answer-main");
      pollWebResearch(data.web_job_id, card, mainEl, data.display_label || data.label);
    }
  } catch (error) {
    console.error("Failed to get an answer:", error);
    hideLoading();
    addBotMessage({
      label_id: 1,
      label: currentSettings.language === "en" ? "Request failed" : "İstek başarısız",
      confidence: 0,
      tokens_per_sec: 0,
      error: error.message
    });
  } finally {
    hideLoading();
    isBusy = false;
    sendBtn.disabled = false;
    questionInput.focus();
  }
}

async function loadSettings() {
  const res = await apiFetch("/api/settings");
  const data = await res.json();
  syncSettingsUI(data);
  const versionValEl = document.getElementById("versionVal");
  if (versionValEl) versionValEl.textContent = data.model_version || "—";
  renderEmptyState();
}

let settingsSaveTimer = null;
let settingsSavePending = false;
let settingsSavePromise = Promise.resolve();

async function saveSettings() {
  const saveButton = document.getElementById("saveSettingsBtn");
  if (settingsSavePending) {
    await settingsSavePromise;
    return saveSettings();
  }
  const payload = {
    show_distribution: true,
    force_prediction: forcePredictionEl.checked,
    persistent_memory: persistentMemoryEl.checked,
    web_research: webResearchEl.checked,
    auto_copy: autoCopyEl.checked,
    min_confidence: parseFloat(minConfEl.value),
    max_memory: parseInt(maxMemEl.value, 10) || 10,
    language: langSelEl.value
  };
  settingsSavePending = true;
  saveButton.disabled = true;
  settingsSavePromise = (async () => {
  try {
    const res = await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    syncSettingsUI(data);
  } catch (error) {
    console.error("Failed to save settings:", error);
    statusMsgEl.textContent = error.message;
    statusMsgEl.style.color = "var(--no)";
    throw error;
  } finally {
    settingsSavePending = false;
    saveButton.disabled = false;
  }
  })();
  return settingsSavePromise;
}

function scheduleSettingsSave() {
  clearTimeout(settingsSaveTimer);
  settingsSaveTimer = setTimeout(saveSettings, 250);
}

minConfEl.addEventListener("input", () => {
  minConfValEl.textContent = Number(minConfEl.value).toFixed(2);
  scheduleSettingsSave();
});
forcePredictionEl.addEventListener("change", scheduleSettingsSave);
persistentMemoryEl.addEventListener("change", scheduleSettingsSave);
webResearchEl.addEventListener("change", scheduleSettingsSave);
autoCopyEl.addEventListener("change", scheduleSettingsSave);
minConfEl.addEventListener("change", scheduleSettingsSave);
maxMemEl.addEventListener("change", scheduleSettingsSave);
langSelEl.addEventListener("change", () => {
  applyLang(langSelEl.value);
  scheduleSettingsSave();
});

document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
  const hadScheduledSave = settingsSaveTimer !== null;
  clearTimeout(settingsSaveTimer);
  try {
    if (settingsSavePending) await settingsSavePromise;
    else if (hadScheduledSave) await saveSettings();
  } catch {
    return;
  }
  settingsPanel.classList.add("hidden");
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  await apiFetch("/api/reset", { method: "POST" });
  renderEmptyState();
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).cleared;
  setTimeout(() => { statusMsgEl.textContent = ""; }, 1800);
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(questionInput.value);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
  const atStart = questionInput.selectionStart === 0 && questionInput.selectionEnd === 0;
  const atEnd = questionInput.selectionStart === questionInput.value.length &&
    questionInput.selectionEnd === questionInput.value.length;
  if ((event.key === "ArrowUp" && questionInput.value && !atStart) ||
      (event.key === "ArrowDown" && questionInput.value && !atEnd)) return;
  if (event.key === "ArrowUp" && historyIndex > 0) {
    if (historyIndex === questionHistory.length) draftQuestion = questionInput.value;
    historyIndex -= 1;
    questionInput.value = questionHistory[historyIndex];
    event.preventDefault();
  } else if (event.key === "ArrowDown" && historyIndex < questionHistory.length) {
    historyIndex += 1;
    questionInput.value = historyIndex === questionHistory.length
      ? draftQuestion
      : questionHistory[historyIndex];
    event.preventDefault();
  }
});

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  installBtn.hidden = false;
});
installBtn.addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  installBtn.hidden = true;
});
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js"));
}
window.addEventListener("offline", () => {
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).offline;
});
window.addEventListener("online", () => {
  statusMsgEl.textContent = "";
});

loadSettings();
