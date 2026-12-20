(() => {
  const sourceBtns = document.querySelectorAll(".source-btn");
  const youtubeGroup = document.getElementById("youtube-input-group");
  const youtubeUrlInput = document.getElementById("youtube-url");
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const dropTitle = document.getElementById("drop-title");
  const dropHint = document.getElementById("drop-hint");
  const modeBtns = document.querySelectorAll(".mode-btn");
  const lyricsGroup = document.getElementById("lyrics-input-group");
  const lyricsTextarea = document.getElementById("lyrics-text");
  const lyricsFileInput = document.getElementById("lyrics-file-input");
  const jobForm = document.getElementById("job-form");
  const submitBtn = document.getElementById("submit-btn");
  const statusCard = document.getElementById("status-card");
  const statusText = document.getElementById("status-text");
  const statusPct = document.getElementById("status-pct");
  const progressFill = document.getElementById("progress-fill");
  const errorBanner = document.getElementById("error-banner");

  const modelSizeSelect = document.getElementById("model-size");
  const languageSelect = document.getElementById("language");
  const granularitySelect = document.getElementById("granularity");
  const isolateVocalsCheckbox = document.getElementById("isolate-vocals");
  const vocalFocusCheckbox = document.getElementById("vocal-focus");
  const useVadCheckbox = document.getElementById("use-vad");
  const metaTitleInput = document.getElementById("meta-title");
  const metaArtistInput = document.getElementById("meta-artist");
  const metaAlbumInput = document.getElementById("meta-album");

  const playerBox = document.getElementById("player-box");
  const videoPlayer = document.getElementById("video-player");
  const audioPlayer = document.getElementById("audio-player");
  const trackLangBadge = document.getElementById("track-lang-badge");
  const trackCountBadge = document.getElementById("track-count-badge");
  const emptyStudio = document.getElementById("empty-studio");
  const studioContent = document.getElementById("studio-content");
  const lyricsListEl = document.getElementById("tab-editor");
  const lrcPreviewWrap = document.getElementById("tab-lrc");
  const lrcPreviewEl = document.getElementById("lrc-preview");

  const fmtBtns = document.querySelectorAll(".fmt-btn");
  const studioTabs = document.querySelectorAll(".studio-tab");
  const copyLrcBtn = document.getElementById("copy-lrc-btn");
  const downloadLrcBtn = document.getElementById("download-lrc-btn");
  const offsetMinusBtn = document.getElementById("offset-minus");
  const offsetPlusBtn = document.getElementById("offset-plus");
  const offsetDisplay = document.getElementById("offset-display");
  const addLineBtn = document.getElementById("add-line-btn");
  const tapSyncBtn = document.getElementById("tap-sync-btn");

  const state = {
    sourceType: "file",
    file: null,
    mode: "transcribe",
    lrcFormat: "standard",
    activeTab: "editor",
    lines: [],
    metadata: {
      title: "",
      artist: "",
      album: "",
      author: "LyricsAuto",
      offset_ms: 0,
      duration: null,
    },
    filename: "lyrics",
    activePlayer: null,
    pollTimer: null,
    rafId: null,
    offsetSeconds: 0,
    previewTimer: null,
    tapSyncActive: false,
    tapIndex: 0,
  };

  async function annotateModelOptions() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const info = await resp.json();
      const cached = new Set(info.cached_models || []);
      const sizes = info.model_sizes_mb || {};
      const baseLabels = {
        tiny: "tiny (fastest)",
        base: "base (fast)",
        small: "small (recommended for music)",
        medium: "medium (high accuracy)",
        turbo: "turbo (fast high-accuracy)",
        "large-v3": "large-v3 (heaviest)",
      };
      Array.from(modelSizeSelect.options).forEach((opt) => {
        const name = opt.value;
        const base = baseLabels[name] || name;
        if (cached.has(name)) {
          opt.textContent = `${base} • ready`;
        } else if (sizes[name]) {
          const mb = sizes[name];
          const sizeStr = mb >= 1000 ? `~${(mb / 1024).toFixed(1)} GB download` : `~${mb} MB download`;
          opt.textContent = `${base} (${sizeStr})`;
        }
      });
    } catch {
      // Ignore if health endpoint not reachable yet
    }
  }
  annotateModelOptions();

  function formatTimestamp(sec) {
    const totalCs = Math.max(0, Math.round(sec * 100));
    const minutes = Math.floor(totalCs / 6000);
    const rem = totalCs % 6000;
    const secs = Math.floor(rem / 100);
    const cs = rem % 100;
    return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
  }

  function parseTimestamp(str) {
    const clean = str.trim().replace(/^\[|\]$/g, "");
    const match = clean.match(/^(\d+):(\d{1,2})(?:[.:](\d{1,3}))?$/);
    if (match) {
      const mins = parseInt(match[1], 10);
      const secs = parseInt(match[2], 10);
      const frac = match[3] ? parseFloat("0." + match[3]) : 0;
      return Math.max(0, mins * 60 + secs + frac);
    }
    const numeric = Number(clean);
    return Number.isFinite(numeric) && numeric >= 0 ? numeric : null;
  }

  function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function updateSubmitEnabled() {
    if (state.sourceType === "youtube") {
      submitBtn.disabled = youtubeUrlInput.value.trim().length === 0;
    } else {
      submitBtn.disabled = !state.file;
    }
  }

  function setSelectedFile(file) {
    state.file = file;
    if (file) {
      dropZone.classList.add("has-file");
      dropTitle.textContent = file.name;
      dropHint.textContent = `${formatFileSize(file.size)} • Ready to process`;
      if (!metaTitleInput.value.trim()) {
        metaTitleInput.placeholder = file.name.replace(/\.[^.]+$/, "");
      }
    } else {
      dropZone.classList.remove("has-file");
      dropTitle.textContent = "Drop audio or video here, or click to browse";
      dropHint.textContent = "MP3, WAV, FLAC, M4A, OGG, MP4, MKV, WEBM, MOV...";
    }
    updateSubmitEnabled();
  }

  sourceBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      sourceBtns.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.sourceType = btn.dataset.source;
      dropZone.classList.toggle("hidden", state.sourceType !== "file");
      youtubeGroup.classList.toggle("hidden", state.sourceType !== "youtube");
      updateSubmitEnabled();
    });
  });

  youtubeUrlInput.addEventListener("input", updateSubmitEnabled);

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setSelectedFile(fileInput.files[0]);
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeBtns.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.mode = btn.dataset.mode;
      lyricsGroup.classList.toggle("hidden", state.mode !== "align");
    });
  });

  lyricsFileInput.addEventListener("change", async () => {
    const f = lyricsFileInput.files && lyricsFileInput.files[0];
    if (!f) return;
    let text = await f.text();
    // Strip existing LRC timestamps if importing an .lrc file for re-alignment
    text = text
      .split(/\r?\n/)
      .map((line) => line.replace(/^\[\d+:\d+(?:\.\d+)?\]\s*/g, "").replace(/<\d+:\d+(?:\.\d+)?>\s*/g, ""))
      .filter((line) => !/^\[(ti|ar|al|by|au|length|offset):/i.test(line.trim()))
      .join("\n");
    lyricsTextarea.value = text.trim();
  });

  fmtBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      fmtBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.lrcFormat = btn.dataset.format;
      scheduleLrcPreview();
    });
  });

  studioTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      studioTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.activeTab = tab.dataset.tab;
      lyricsListEl.classList.toggle("hidden", state.activeTab !== "editor");
      lrcPreviewWrap.classList.toggle("hidden", state.activeTab !== "lrc");
      if (state.activeTab === "lrc") {
        refreshLrcPreview();
      }
    });
  });

  function showError(msg) {
    if (!msg) {
      errorBanner.classList.add("hidden");
      errorBanner.textContent = "";
      return;
    }
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function updateStatus(pct, msg) {
    statusCard.classList.remove("hidden");
    statusText.textContent = msg;
    statusPct.textContent = `${pct}%`;
    progressFill.style.width = `${pct}%`;
  }

  function syncMetadataFromInputs() {
    state.metadata.title = metaTitleInput.value.trim() || state.metadata.title;
    state.metadata.artist = metaArtistInput.value.trim();
    state.metadata.album = metaAlbumInput.value.trim();
  }

  [metaTitleInput, metaArtistInput, metaAlbumInput].forEach((input) => {
    input.addEventListener("input", () => {
      state.metadata.title = metaTitleInput.value.trim();
      state.metadata.artist = metaArtistInput.value.trim();
      state.metadata.album = metaAlbumInput.value.trim();
      scheduleLrcPreview();
    });
  });

  function shiftLineTiming(line, newStart) {
    const delta = newStart - line.start;
    line.start = Math.max(0, Number(newStart.toFixed(3)));
    line.end = Math.max(line.start, Number((line.end + delta).toFixed(3)));
    if (Array.isArray(line.words)) {
      line.words = line.words.map((w) => ({
        ...w,
        start: Math.max(0, Number((w.start + delta).toFixed(3))),
        end: Math.max(0, Number((w.end + delta).toFixed(3))),
      }));
    }
  }

  function renderLines() {
    lyricsListEl.innerHTML = "";
    trackCountBadge.textContent = `${state.lines.length} lines`;
    trackCountBadge.classList.remove("hidden");

    state.lines.forEach((line, idx) => {
      const row = document.createElement("div");
      row.className = "lyric-row";
      row.dataset.lineId = line.id;

      const timeInput = document.createElement("input");
      timeInput.type = "text";
      timeInput.className = "time-input";
      timeInput.value = formatTimestamp(line.start);
      timeInput.title = "Click to seek, or type mm:ss.xx to edit timestamp";
      timeInput.addEventListener("click", () => {
        if (state.activePlayer) {
          state.activePlayer.currentTime = line.start;
          if (state.activePlayer.paused) {
            state.activePlayer.play().catch(() => {});
          }
        }
      });
      timeInput.addEventListener("change", () => {
        const parsed = parseTimestamp(timeInput.value);
        if (parsed === null) {
          timeInput.value = formatTimestamp(line.start);
          return;
        }
        shiftLineTiming(line, parsed);
        state.lines.sort((a, b) => a.start - b.start);
        renderLines();
        scheduleLrcPreview();
      });

      const syncBtn = document.createElement("button");
      syncBtn.type = "button";
      syncBtn.className = "sync-btn";
      syncBtn.title = "Set timestamp to current playback time";
      syncBtn.textContent = "⏱";
      syncBtn.addEventListener("click", () => {
        const t = state.activePlayer ? state.activePlayer.currentTime : 0;
        shiftLineTiming(line, t);
        timeInput.value = formatTimestamp(line.start);
        state.tapIndex = Math.min(state.lines.length - 1, idx + 1);
        updateTapTargetHighlight();
        scheduleLrcPreview();
      });

      const mainCol = document.createElement("div");
      mainCol.className = "lyric-main";

      const textInput = document.createElement("input");
      textInput.type = "text";
      textInput.className = "line-text-input";
      textInput.value = line.text;
      textInput.addEventListener("input", () => {
        line.text = textInput.value;
        scheduleLrcPreview();
      });
      mainCol.appendChild(textInput);

      if (line.words && line.words.length > 0) {
        const wordWrap = document.createElement("div");
        wordWrap.className = "word-karaoke";
        line.words.forEach((w, wIdx) => {
          const span = document.createElement("span");
          span.className = "word-chip";
          span.dataset.wIdx = String(wIdx);
          span.textContent = w.text;
          wordWrap.appendChild(span);
        });
        mainCol.appendChild(wordWrap);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "del-btn";
      delBtn.title = "Delete line";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", () => {
        state.lines.splice(idx, 1);
        renderLines();
        scheduleLrcPreview();
      });

      row.append(timeInput, syncBtn, mainCol, delBtn);
      lyricsListEl.appendChild(row);
    });
    updateTapTargetHighlight();
  }

  function updateTapTargetHighlight() {
    const rows = lyricsListEl.querySelectorAll(".lyric-row");
    rows.forEach((row, idx) => {
      row.classList.toggle("tap-target", state.tapSyncActive && idx === state.tapIndex);
    });
  }

  function stampCurrentTapLine() {
    if (!state.lines.length || !state.activePlayer) return;
    if (state.tapIndex >= state.lines.length) {
      state.tapSyncActive = false;
      tapSyncBtn.classList.remove("active");
      tapSyncBtn.textContent = "Tap Sync (Space)";
      updateTapTargetHighlight();
      return;
    }

    const idx = state.tapIndex;
    const line = state.lines[idx];
    shiftLineTiming(line, state.activePlayer.currentTime);
    const row = lyricsListEl.children[idx];
    if (row) {
      const input = row.querySelector(".time-input");
      if (input) input.value = formatTimestamp(line.start);
    }

    state.tapIndex = idx + 1;
    if (state.tapIndex >= state.lines.length) {
      state.tapSyncActive = false;
      tapSyncBtn.classList.remove("active");
      tapSyncBtn.textContent = "Tap Sync (Space)";
    } else {
      const nextRow = lyricsListEl.children[state.tapIndex];
      if (nextRow) nextRow.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    updateTapTargetHighlight();
    scheduleLrcPreview();
  }

  tapSyncBtn.addEventListener("click", () => {
    state.tapSyncActive = !state.tapSyncActive;
    if (state.tapSyncActive) {
      if (state.tapIndex >= state.lines.length) state.tapIndex = 0;
      tapSyncBtn.classList.add("active");
      tapSyncBtn.textContent = "Tap Active (Space) • Stop";
      if (state.activePlayer && state.activePlayer.paused) {
        state.activePlayer.play().catch(() => {});
      }
      const targetRow = lyricsListEl.children[state.tapIndex];
      if (targetRow) targetRow.scrollIntoView({ behavior: "smooth", block: "center" });
    } else {
      tapSyncBtn.classList.remove("active");
      tapSyncBtn.textContent = "Tap Sync (Space)";
    }
    updateTapTargetHighlight();
  });

  document.addEventListener("keydown", (e) => {
    if (!state.tapSyncActive || e.code !== "Space") return;
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    e.preventDefault();
    stampCurrentTapLine();
  });

  function applyGlobalOffset(deltaSec) {
    if (!state.lines.length) return;
    state.offsetSeconds = Number((state.offsetSeconds + deltaSec).toFixed(2));
    offsetDisplay.textContent = `${state.offsetSeconds >= 0 ? "+" : ""}${state.offsetSeconds.toFixed(2)}s`;

    state.lines.forEach((line) => {
      line.start = Math.max(0, Number((line.start + deltaSec).toFixed(3)));
      line.end = Math.max(line.start, Number((line.end + deltaSec).toFixed(3)));
      if (Array.isArray(line.words)) {
        line.words = line.words.map((w) => ({
          ...w,
          start: Math.max(0, Number((w.start + deltaSec).toFixed(3))),
          end: Math.max(0, Number((w.end + deltaSec).toFixed(3))),
        }));
      }
    });
    renderLines();
    scheduleLrcPreview();
  }

  offsetMinusBtn.addEventListener("click", () => applyGlobalOffset(-0.1));
  offsetPlusBtn.addEventListener("click", () => applyGlobalOffset(0.1));

  addLineBtn.addEventListener("click", () => {
    const t = state.activePlayer ? state.activePlayer.currentTime : 0;
    state.lines.push({
      id: `line-${Date.now()}`,
      start: Number(t.toFixed(3)),
      end: Number((t + 2.0).toFixed(3)),
      text: "New lyric line",
      words: [],
    });
    state.lines.sort((a, b) => a.start - b.start);
    renderLines();
    scheduleLrcPreview();
  });

  function buildExportPayload() {
    syncMetadataFromInputs();
    return {
      lines: state.lines,
      metadata: state.metadata,
      lrc_format: state.lrcFormat,
      filename: state.filename,
    };
  }

  async function refreshLrcPreview() {
    if (!state.lines.length) {
      lrcPreviewEl.value = "";
      return;
    }
    try {
      const resp = await fetch("/api/lrc/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildExportPayload()),
      });
      if (resp.ok) {
        lrcPreviewEl.value = await resp.text();
      }
    } catch {
      // Keep existing preview if network hiccups
    }
  }

  function scheduleLrcPreview() {
    clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(refreshLrcPreview, 140);
  }

  copyLrcBtn.addEventListener("click", async () => {
    await refreshLrcPreview();
    try {
      await navigator.clipboard.writeText(lrcPreviewEl.value);
      const orig = copyLrcBtn.textContent;
      copyLrcBtn.textContent = "Copied!";
      setTimeout(() => {
        copyLrcBtn.textContent = orig;
      }, 1500);
    } catch {
      lrcPreviewEl.select();
      document.execCommand("copy");
    }
  });

  downloadLrcBtn.addEventListener("click", async () => {
    const resp = await fetch("/api/lrc/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildExportPayload()),
    });
    if (!resp.ok) {
      showError("Failed to generate LRC download.");
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const disposition = resp.headers.get("Content-Disposition") || "";
    const match = disposition.match(/filename="([^"]+)"/);
    a.download = match ? match[1] : `${state.filename}.lrc`;
    a.href = url;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  function updateKaraokeHighlight() {
    if (!state.activePlayer || !state.lines.length) return;
    const t = state.activePlayer.currentTime;

    let activeIdx = -1;
    for (let i = 0; i < state.lines.length; i++) {
      if (t >= state.lines[i].start - 0.05) {
        activeIdx = i;
      } else {
        break;
      }
    }

    const rows = lyricsListEl.querySelectorAll(".lyric-row");
    rows.forEach((row, idx) => {
      const isActive = idx === activeIdx;
      const wasActive = row.classList.contains("active");
      row.classList.toggle("active", isActive);

      if (isActive && !wasActive) {
        row.scrollIntoView({ behavior: "smooth", block: "center" });
      }

      const line = state.lines[idx];
      if (line && line.words && line.words.length) {
        const chips = row.querySelectorAll(".word-chip");
        chips.forEach((chip, wIdx) => {
          const w = line.words[wIdx];
          if (!w) return;
          const isCurrent = isActive && t >= w.start && t <= w.end + 0.08;
          const isSpoken = isActive && t > w.end + 0.08;
          chip.classList.toggle("current", isCurrent);
          chip.classList.toggle("spoken", isSpoken);
        });
      }
    });
  }

  function startKaraokeLoop() {
    cancelAnimationFrame(state.rafId);
    const tick = () => {
      updateKaraokeHighlight();
      if (state.activePlayer && !state.activePlayer.paused) {
        state.rafId = requestAnimationFrame(tick);
      }
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function setupPlayer(result) {
    playerBox.classList.remove("hidden");
    videoPlayer.pause();
    audioPlayer.pause();
    videoPlayer.removeAttribute("src");
    audioPlayer.removeAttribute("src");

    if (result.media_type === "video") {
      audioPlayer.classList.add("hidden");
      videoPlayer.classList.remove("hidden");
      videoPlayer.src = result.media_url;
      state.activePlayer = videoPlayer;
    } else {
      videoPlayer.classList.add("hidden");
      audioPlayer.classList.remove("hidden");
      audioPlayer.src = result.media_url;
      state.activePlayer = audioPlayer;
    }

    state.activePlayer.ontimeupdate = updateKaraokeHighlight;
    state.activePlayer.onplay = startKaraokeLoop;
    state.activePlayer.onseeked = updateKaraokeHighlight;
  }

  function applyResult(result) {
    state.lines = result.lines || [];
    state.metadata = result.metadata || state.metadata;
    state.filename = (result.filename || "lyrics").replace(/\.[^.]+$/, "");
    state.offsetSeconds = 0;
    offsetDisplay.textContent = "0.00s";
    state.tapSyncActive = false;
    state.tapIndex = 0;
    tapSyncBtn.classList.remove("active");
    tapSyncBtn.textContent = "Tap Sync (Space)";

    if (result.granularity === "line" && state.lrcFormat !== "standard") {
      state.lrcFormat = "standard";
      fmtBtns.forEach((b) => b.classList.toggle("active", b.dataset.format === "standard"));
    }

    if (!metaTitleInput.value.trim() && state.metadata.title) {
      metaTitleInput.value = state.metadata.title;
    }
    if (!metaArtistInput.value.trim() && state.metadata.artist) {
      metaArtistInput.value = state.metadata.artist;
    }
    if (!metaAlbumInput.value.trim() && state.metadata.album) {
      metaAlbumInput.value = state.metadata.album;
    }

    if (result.detected_language) {
      trackLangBadge.textContent = `Detected: ${result.detected_language.toUpperCase()}`;
      trackLangBadge.classList.remove("hidden");
    } else {
      trackLangBadge.classList.add("hidden");
    }

    emptyStudio.classList.add("hidden");
    studioContent.classList.remove("hidden");
    copyLrcBtn.disabled = state.lines.length === 0;
    downloadLrcBtn.disabled = state.lines.length === 0;

    setupPlayer(result);
    renderLines();
    lrcPreviewEl.value =
      state.lrcFormat === "enhanced" ? result.lrc_enhanced : result.lrc_standard;
  }

  async function pollJob(jobId) {
    try {
      const resp = await fetch(`/api/jobs/${jobId}`);
      if (!resp.ok) {
        throw new Error("Failed to check job status.");
      }
      const data = await resp.json();
      updateStatus(data.progress, data.message);

      if (data.status === "completed" && data.result) {
        submitBtn.disabled = false;
        applyResult(data.result);
        return;
      }
      if (data.status === "failed") {
        submitBtn.disabled = false;
        showError(data.error || "Transcription failed.");
        return;
      }
      state.pollTimer = setTimeout(() => pollJob(jobId), 750);
    } catch (err) {
      submitBtn.disabled = false;
      showError(err.message || "Connection error while polling job.");
    }
  }

  jobForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const isYouTube = state.sourceType === "youtube";
    const ytUrl = youtubeUrlInput.value.trim();
    if (!isYouTube && !state.file) return;
    if (isYouTube && !ytUrl) return;

    clearTimeout(state.pollTimer);
    showError("");

    if (state.mode === "align" && !lyricsTextarea.value.trim()) {
      showError("Please paste your lyrics before running 'Align My Lyrics' mode.");
      return;
    }

    const formData = new FormData();
    if (isYouTube) {
      formData.append("youtube_url", ytUrl);
    } else {
      formData.append("file", state.file);
    }
    formData.append("mode", state.mode);
    formData.append("granularity", granularitySelect.value);
    formData.append("model_size", modelSizeSelect.value);
    formData.append("language", languageSelect.value);
    formData.append("lyrics_text", lyricsTextarea.value);
    formData.append("isolate_vocals", String(isolateVocalsCheckbox.checked));
    formData.append("vocal_focus", String(vocalFocusCheckbox.checked));
    formData.append("use_vad", String(useVadCheckbox.checked));
    formData.append("title", metaTitleInput.value.trim());
    formData.append("artist", metaArtistInput.value.trim());
    formData.append("album", metaAlbumInput.value.trim());

    submitBtn.disabled = true;
    updateStatus(3, isYouTube ? "Connecting to YouTube..." : "Uploading media file...");

    try {
      const resp = await fetch("/api/jobs", {
        method: "POST",
        body: formData,
      });
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.detail || "Upload failed.");
      }
      updateStatus(payload.progress, payload.message);
      pollJob(payload.job_id);
    } catch (err) {
      submitBtn.disabled = false;
      showError(err.message || "Failed to start processing.");
    }
  });
})();
