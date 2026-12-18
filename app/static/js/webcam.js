// MARKLENS AI Phase 8B: Live getUserMedia capture, single in-flight drop-frame, Canvas overlay, explicit save

document.addEventListener("DOMContentLoaded", () => {
  const video = document.getElementById("webcamVideo");
  const overlay = document.getElementById("webcamOverlayCanvas");
  const placeholder = document.getElementById("webcamPlaceholder");
  const startBtn = document.getElementById("startCameraBtn");
  const stopBtn = document.getElementById("stopCameraBtn");
  const saveBtn = document.getElementById("saveWebcamBtn");
  const fpsSelect = document.getElementById("fpsSelect");
  const badge = document.getElementById("cameraStatusBadge");
  const errorBox = document.getElementById("webcamErrorAlert");
  const latencyEl = document.getElementById("telemetryLatency");
  const fpsEl = document.getElementById("telemetryFps");
  const droppedEl = document.getElementById("telemetryDropped");
  const detListEl = document.getElementById("webcamDetectionsList");
  const csrfToken = document.getElementById("webcamCsrfToken")?.value || "";
  const detectUrl = document.getElementById("webcamDetectUrl")?.value || "/webcam/detect";
  const saveUrl = document.getElementById("webcamSaveUrl")?.value || "/webcam/save";

  if (!video || !startBtn) return;

  const captureCanvas = document.createElement("canvas");
  let mediaStream = null;
  let timerId = null;
  let inFlight = false;
  let droppedFrames = 0;
  let lastSuccessTs = null;
  let lastFrameBlob = null;

  function showError(msg) {
    if (!errorBox) return;
    errorBox.textContent = msg;
    errorBox.classList.remove("d-none");
  }

  function clearError() {
    if (errorBox) errorBox.classList.add("d-none");
  }

  function setCameraActive(active) {
    if (active) {
      badge.className = "badge text-bg-danger px-3 py-2";
      badge.innerHTML = '<i class="bi bi-record-circle-fill me-1"></i> CAMERA ACTIVE';
      startBtn.classList.add("d-none");
      stopBtn.classList.remove("d-none");
      saveBtn.classList.remove("d-none");
      if (placeholder) placeholder.classList.add("d-none");
    } else {
      badge.className = "badge text-bg-secondary px-3 py-2";
      badge.innerHTML = '<i class="bi bi-camera-video-off me-1"></i> CAMERA IDLE';
      startBtn.classList.remove("d-none");
      stopBtn.classList.add("d-none");
      if (placeholder) placeholder.classList.remove("d-none");
    }
  }

  function stopCamera() {
    if (timerId) {
      clearInterval(timerId);
      timerId = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    video.srcObject = null;
    inFlight = false;
    const ctx = overlay.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, overlay.width, overlay.height);
    setCameraActive(false);
  }

  function drawOverlayBoxes(detections, frameW, frameH) {
    const dispW = video.clientWidth || frameW || 640;
    const dispH = video.clientHeight || frameH || 480;
    overlay.width = dispW;
    overlay.height = dispH;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, dispW, dispH);

    const sx = dispW / (frameW || 1);
    const sy = dispH / (frameH || 1);

    detections.forEach((d, idx) => {
      const [x1, y1, x2, y2] = d.bbox;
      const x = x1 * sx;
      const y = y1 * sy;
      const w = Math.max(4, (x2 - x1) * sx);
      const h = Math.max(4, (y2 - y1) * sy);

      ctx.strokeStyle = "#22D3EE";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x, y, w, h);

      const text = `#${idx + 1} ${d.predicted_brand} (${Math.round(d.similarity_score * 100)}% ${d.band})`;
      ctx.font = "600 12px Inter, sans-serif";
      const tw = ctx.measureText(text).width + 12;
      const ly = Math.max(0, y - 22);
      ctx.fillStyle = "rgba(8, 12, 25, 0.88)";
      ctx.fillRect(x, ly, tw, 20);
      ctx.fillStyle = "#22D3EE";
      ctx.fillText(text, x + 6, ly + 14);
    });
  }

  function renderDetectionCards(detections) {
    if (!detections.length) {
      detListEl.innerHTML = '<div class="text-muted-ml">No candidate logos detected in current frame.</div>';
      return;
    }
    detListEl.innerHTML = detections
      .map((d, idx) => {
        const pct = (d.similarity_score * 100).toFixed(1);
        const pillCls =
          d.band === "Low"
            ? "sim-pill-low"
            : d.band === "Moderate"
              ? "sim-pill-moderate"
              : "sim-pill-high";
        const demoBadge = d.is_demo_output ? '<span class="badge text-bg-warning ms-1">DEMO</span>' : "";
        return `
          <div class="p-2 mb-2 rounded-3" style="background: var(--bg-elevated); border: 1px solid var(--border-card);">
            <div class="d-flex justify-content-between align-items-center mb-1">
              <strong>#${idx + 1} ${d.predicted_brand}${demoBadge}</strong>
              <span class="sim-pill ${pillCls}">${d.band} ${pct}%</span>
            </div>
            <div class="text-muted-ml">Detector conf: ${(d.detection_confidence * 100).toFixed(1)}%</div>
          </div>`;
      })
      .join("");
  }

  async function captureAndSendFrame() {
    if (!mediaStream || video.readyState < 2) return;
    if (inFlight) {
      droppedFrames += 1;
      droppedEl.textContent = String(droppedFrames);
      return;
    }

    const srcW = video.videoWidth || 640;
    const srcH = video.videoHeight || 480;
    const targetW = Math.min(640, srcW);
    const targetH = Math.round((targetW / srcW) * srcH);
    captureCanvas.width = targetW;
    captureCanvas.height = targetH;
    const cctx = captureCanvas.getContext("2d");
    cctx.drawImage(video, 0, 0, targetW, targetH);

    inFlight = true;
    try {
      const blob = await new Promise((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.75)
      );
      if (!blob) return;
      lastFrameBlob = blob;

      const fd = new FormData();
      fd.append("frame", blob, "frame.jpg");

      const t0 = performance.now();
      const resp = await fetch(detectUrl, {
        method: "POST",
        headers: { "X-CSRFToken": csrfToken },
        body: fd,
      });
      const rttMs = performance.now() - t0;

      if (resp.status === 429) {
        droppedFrames += 1;
        droppedEl.textContent = String(droppedFrames);
        return;
      }
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Webcam inference error.");
        return;
      }

      clearError();
      const now = performance.now();
      if (lastSuccessTs) {
        const effFps = 1000 / Math.max(1, now - lastSuccessTs);
        fpsEl.textContent = effFps.toFixed(1);
      }
      lastSuccessTs = now;
      latencyEl.textContent = `${Math.round(rttMs)} ms`;

      drawOverlayBoxes(data.detections || [], data.frame_width, data.frame_height);
      renderDetectionCards(data.detections || []);
    } catch (err) {
      showError("Network interruption while streaming webcam frame.");
    } finally {
      inFlight = false;
    }
  }

  function startCaptureLoop() {
    if (timerId) clearInterval(timerId);
    const fps = Math.max(2, Math.min(5, Number(fpsSelect.value) || 3));
    const intervalMs = Math.round(1000 / fps);
    timerId = setInterval(captureAndSendFrame, intervalMs);
  }

  startBtn.addEventListener("click", async () => {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Your browser does not support navigator.mediaDevices.getUserMedia.");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      video.srcObject = mediaStream;
      droppedFrames = 0;
      droppedEl.textContent = "0";
      setCameraActive(true);
      startCaptureLoop();
    } catch (err) {
      showError("Camera permission denied or no webcam device detected.");
    }
  });

  stopBtn.addEventListener("click", stopCamera);
  fpsSelect.addEventListener("change", () => {
    if (mediaStream) startCaptureLoop();
  });

  saveBtn.addEventListener("click", async () => {
    if (!lastFrameBlob) {
      showError("Capture at least one active frame before saving analysis.");
      return;
    }
    saveBtn.disabled = true;
    try {
      const fd = new FormData();
      fd.append("frame", lastFrameBlob, "webcam_snapshot.jpg");
      const resp = await fetch(saveUrl, {
        method: "POST",
        headers: { "X-CSRFToken": csrfToken },
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Unable to save webcam analysis.");
        saveBtn.disabled = false;
        return;
      }
      stopCamera();
      window.location.href = data.redirect_url;
    } catch {
      showError("Failed to save webcam snapshot.");
      saveBtn.disabled = false;
    }
  });

  window.addEventListener("beforeunload", stopCamera);
});
