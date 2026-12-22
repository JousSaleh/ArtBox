(() => {
  const API = "";
  window.ArtBox = {
    api: async (path, options = {}) => {
      const response = await fetch(`${API}${path}`, options);
      const contentType = response.headers.get("content-type") || "";
      const payload = contentType.includes("application/json") ? await response.json() : await response.text();
      if (!response.ok) {
        const message = typeof payload === "object" ? (payload.detail || payload.message || "Request failed") : payload;
        throw new Error(message);
      }
      return payload;
    },
    jobId: () => sessionStorage.getItem("artbox_job_id"),
    escape: (value) => String(value ?? "").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch])),
    setStatus: (element, message, type = "") => {
      if (!element) return;
      element.textContent = message;
      element.className = `form-status ${type}`.trim();
    }
  };
})();

// Keep previews inside the current page so upload selections stay intact.
(() => {
  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-label", "Artwork preview");
  dialog.innerHTML = '<button aria-label="Close preview">×</button><img alt=""><p></p>';
  document.body.append(dialog);
  dialog.onclick = event => {
    if (event.target === dialog || event.target.closest("button")) dialog.close();
  };
  document.addEventListener("click", event => {
    const img = event.target.closest(".view")?.querySelector("img");
    if (!img) return;
    dialog.querySelector("img").src = img.src;
    dialog.querySelector("img").alt = img.alt;
    dialog.querySelector("p").textContent = img.alt;
    dialog.showModal();
  });
  if (!ArtBox.jobId()) {
    for (const link of document.querySelectorAll('nav a[href="/features.html"],nav a[href="/results.html"]')) {
      link.title = "Upload artworks first";
    }
  }
})();
