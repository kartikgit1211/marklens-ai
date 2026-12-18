// MARKLENS AI Client Behavior: Theme Toggle, Sidebar Drawer, Drag-Drop Preview, Canvas Boxes, Blend Slider

document.addEventListener("DOMContentLoaded", () => {
  initThemeToggle();
  initSidebarDrawer();
  initUploadDropzone();
  initDetectionCanvases();
  initBlendSlider();
});

function initThemeToggle() {
  const root = document.documentElement;
  const saved = localStorage.getItem("marklens_theme") || "dark";
  root.setAttribute("data-theme", saved);

  const btn = document.getElementById("themeToggleBtn");
  if (!btn) return;
  const syncLabel = () => {
    const current = root.getAttribute("data-theme") || "dark";
    btn.innerHTML =
      current === "dark"
        ? '<i class="bi bi-sun"></i> Light'
        : '<i class="bi bi-moon-stars"></i> Dark';
  };
  syncLabel();
  btn.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("marklens_theme", next);
    syncLabel();
  });
}

function initSidebarDrawer() {
  const toggleBtn = document.getElementById("sidebarToggleBtn");
  const sidebar = document.getElementById("appSidebar");
  if (!toggleBtn || !sidebar) return;
  toggleBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });
}

function initUploadDropzone() {
  const dropzone = document.getElementById("uploadDropzone");
  const input = document.getElementById("imageInput");
  const previewWrap = document.getElementById("previewContainer");
  const previewImg = document.getElementById("imagePreview");
  const fileMeta = document.getElementById("fileMeta");
  const errorBox = document.getElementById("clientUploadError");
  const form = document.getElementById("uploadForm");
  const progressWrap = document.getElementById("uploadProgressWrap");

  if (!dropzone || !input) return;

  const allowedTypes = ["image/jpeg", "image/png"];
  const maxBytes = 10 * 1024 * 1024;

  const handleFile = (file) => {
    if (!file) return;
    if (errorBox) errorBox.classList.add("d-none");

    const ext = file.name.split(".").pop().toLowerCase();
    if (!["jpg", "jpeg", "png"].includes(ext) && !allowedTypes.includes(file.type)) {
      if (errorBox) {
        errorBox.textContent = "Unsupported file format. Only JPG, JPEG, and PNG files are allowed.";
        errorBox.classList.remove("d-none");
      }
      input.value = "";
      return;
    }
    if (file.size > maxBytes) {
      if (errorBox) {
        errorBox.textContent = "File exceeds the 10 MB maximum upload limit.";
        errorBox.classList.remove("d-none");
      }
      input.value = "";
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      if (previewImg && previewWrap) {
        previewImg.src = e.target.result;
        previewWrap.classList.remove("d-none");
      }
      if (fileMeta) {
        const kb = (file.size / 1024).toFixed(1);
        fileMeta.textContent = `${file.name} (${kb} KB)`;
      }
    };
    reader.readAsDataURL(file);
  };

  dropzone.addEventListener("click", () => input.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      input.files = files;
      handleFile(files[0]);
    }
  });

  input.addEventListener("change", () => {
    if (input.files && input.files.length > 0) {
      handleFile(input.files[0]);
    }
  });

  if (form && progressWrap) {
    form.addEventListener("submit", () => {
      if (input.files && input.files.length > 0) {
        progressWrap.classList.remove("d-none");
      }
    });
  }
}

function initDetectionCanvases() {
  const stages = document.querySelectorAll("[data-detection-canvas]");
  stages.forEach((stage) => {
    const img = stage.querySelector("img");
    const canvas = stage.querySelector("canvas");
    const boxesRaw = stage.getAttribute("data-boxes");
    if (!img || !canvas || !boxesRaw) return;

    let boxes = [];
    try {
      boxes = JSON.parse(boxesRaw);
    } catch {
      return;
    }

    const draw = () => {
      const natW = img.naturalWidth || 1;
      const natH = img.naturalHeight || 1;
      const dispW = img.clientWidth || natW;
      const dispH = img.clientHeight || natH;
      canvas.width = dispW;
      canvas.height = dispH;

      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, dispW, dispH);
      const sx = dispW / natW;
      const sy = dispH / natH;

      boxes.forEach((b, idx) => {
        const x = b.x1 * sx;
        const y = b.y1 * sy;
        const w = Math.max(4, (b.x2 - b.x1) * sx);
        const h = Math.max(4, (b.y2 - b.y1) * sy);

        ctx.strokeStyle = "#22D3EE";
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x, y, w, h);

        const label = `#${idx + 1} ${b.brand} (${Math.round(b.conf * 100)}%)`;
        ctx.font = "600 12px Inter, sans-serif";
        const textW = ctx.measureText(label).width + 12;
        const labelY = Math.max(0, y - 22);
        ctx.fillStyle = "rgba(8, 12, 25, 0.88)";
        ctx.fillRect(x, labelY, textW, 20);
        ctx.fillStyle = "#22D3EE";
        ctx.fillText(label, x + 6, labelY + 14);
      });
    };

    if (img.complete) draw();
    img.addEventListener("load", draw);
    window.addEventListener("resize", draw);
  });
}

function initBlendSlider() {
  const slider = document.getElementById("blendOpacitySlider");
  const topLayer = document.getElementById("blendTopLayer");
  const label = document.getElementById("blendPercentLabel");
  if (!slider || !topLayer) return;

  const update = () => {
    const val = Number(slider.value);
    topLayer.style.opacity = (val / 100).toFixed(2);
    if (label) label.textContent = `${val}% Registered Overlay`;
  };
  update();
  slider.addEventListener("input", update);
}
