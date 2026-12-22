(() => {
  const input = document.getElementById("file-input");
  const dropZone = document.getElementById("drop-zone");
  const browse = document.getElementById("browse-button");
  const previewGrid = document.getElementById("preview-grid");
  const countLabel = document.getElementById("file-count");
  const clearButton = document.getElementById("clear-button");
  const form = document.getElementById("upload-form");
  const submitButton = document.getElementById("analyze-button");
  const status = document.getElementById("upload-status");
  let selectedFiles = [];

  const imageTypes = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"]);
  const update = () => {
    countLabel.textContent = selectedFiles.length;
    clearButton.hidden = selectedFiles.length === 0;
    document.querySelector(".settings-summary div:last-child strong").textContent =
      selectedFiles.length >= 4 ? Math.ceil(1.2 * selectedFiles.length / 4) : "Dynamic";
    submitButton.disabled = selectedFiles.length < 4 || selectedFiles.length > 500;
    previewGrid.querySelectorAll("img").forEach(img => URL.revokeObjectURL(img.src));
    previewGrid.innerHTML = "";
    if (!selectedFiles.length) {
      previewGrid.innerHTML = '<div class="empty-selection"><span>▧</span><p>Your selected artworks will appear here.</p></div>';
      ArtBox.setStatus(status, "Select at least four images to continue.");
      return;
    }
    selectedFiles.forEach((file, index) => {
      const card = document.createElement("div");
      card.className = "preview-item";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = URL.createObjectURL(file);
      img.alt = file.name;
      const name = document.createElement("p");
      name.textContent = file.name;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "remove-image";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${file.name}`);
      remove.addEventListener("click", () => { selectedFiles.splice(index, 1); update(); });
      const view = document.createElement("button");
      view.type = "button";
      view.className = "view";
      view.append(img);
      card.append(view, name, remove);
      previewGrid.append(card);
    });
    if (selectedFiles.length < 4) ArtBox.setStatus(status, `Add ${4 - selectedFiles.length} more image(s).`);
    else if (selectedFiles.length > 500) ArtBox.setStatus(status, "A maximum of 500 images is supported.", "error");
    else ArtBox.setStatus(status, `${selectedFiles.length} images ready for feature extraction.`, "success");
  };

  const addFiles = (files) => {
    const incoming = Array.from(files || []);
    const invalid = incoming.filter(file => !imageTypes.has(file.type));
    const oversized = incoming.filter(f => imageTypes.has(f.type) && f.size > 20 * 1024 * 1024);
    const valid = incoming.filter(file => imageTypes.has(file.type) && file.size <= 20 * 1024 * 1024);
    const keys = new Set(selectedFiles.map(f => `${f.name}-${f.size}-${f.lastModified}`));
    valid.forEach(file => {
      const key = `${file.name}-${file.size}-${file.lastModified}`;
      if (!keys.has(key)) { selectedFiles.push(file); keys.add(key); }
    });
    update();
    if (invalid.length || oversized.length) ArtBox.setStatus(status, status.textContent + " Skipped " + (invalid.length + oversized.length) + " unsupported or oversized files.", "error");
  };

  browse.addEventListener("click", () => input.click());
  input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });
  clearButton.addEventListener("click", () => { selectedFiles = []; update(); });
  ["dragenter", "dragover"].forEach(eventName => dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach(eventName => dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.remove("dragover"); }));
  dropZone.addEventListener("drop", event => addFiles(event.dataTransfer.files));

  document.querySelectorAll(".algorithm-option").forEach(label => {
    label.addEventListener("click", () => {
      document.querySelectorAll(".algorithm-option").forEach(el => el.classList.remove("selected"));
      label.classList.add("selected");
      label.querySelector("input").checked = true;
    });
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (selectedFiles.length < 4 || selectedFiles.length > 500) return;
    const algorithm = document.querySelector('input[name="algorithm"]:checked').value;
    const formData = new FormData();
    selectedFiles.forEach(file => formData.append("files", file, file.name));
    form.querySelectorAll(".upload-main, .algorithm-option").forEach(el => el.inert = true);
    submitButton.disabled = true;
    submitButton.innerHTML = 'Extracting features <span class="spinner"></span>';
    ArtBox.setStatus(status, "Uploading images and running CLIP. The first run may take a few minutes…");
    try {
      const result = await ArtBox.api("/api/extract", { method: "POST", body: formData });
      sessionStorage.setItem("artbox_job_id", result.job_id);
      sessionStorage.setItem("artbox_algorithm", algorithm);
      window.location.href = "/features.html";
    } catch (error) {
      ArtBox.setStatus(status, error.message, "error");
      form.querySelectorAll(".upload-main, .algorithm-option").forEach(el => el.inert = false);
      submitButton.disabled = false;
      submitButton.innerHTML = 'Analyze artworks <span>↗</span>';
    }
  });

  update();
})();

ArtBox.api("/api/health").then(({ probe_files }) => {
  const missing = ["medium", "theme", "color", "style"].filter(key => !probe_files?.[key]);
  // Only a problem is worth showing here.
  document.getElementById("model-status").textContent =
    missing.length ? "Missing probe files: " + missing.join(", ") + ". ArtBox will use CLIP for these features." : "";
}).catch(() => {
  document.getElementById("model-status").textContent = "Could not check model status.";
});
