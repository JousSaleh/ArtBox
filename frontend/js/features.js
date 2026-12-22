(() => {
  const grid = document.getElementById("features-grid");
  const heading = document.getElementById("feature-count");
  const button = document.getElementById("group-button");
  const status = document.getElementById("group-status");
  const download = document.getElementById("download-features");
  const jobId = ArtBox.jobId();
  if (!jobId) { window.location.replace("/upload.html"); return; }
  download.href = `/api/jobs/${jobId}/features.csv`;

  const renderCard = item => {
    const confidence = item.confidence || {};
    const card = document.createElement("article");
    card.className = "artwork-card";
    card.innerHTML = `
      <button type="button" class="view"><img loading="lazy" src="${ArtBox.escape(item.image_url)}" alt="${ArtBox.escape(item.filename)}"></button>
      <div class="artwork-card-body">
        <div class="artwork-card-title"><strong>${ArtBox.escape(item.filename)}</strong></div>
        <div class="feature-head"><span>Score</span></div>
        ${["medium","theme","color","style"].map(key => {
          const score = confidence[key];
          return `<div class="feature-row"><a href="/guide.html#${key}">${key[0].toUpperCase()+key.slice(1)}</a>
            <b>${ArtBox.escape(item[key])}</b><span>${score == null ? "—" : Math.round(score*100)+"%"}</span></div>`;
        }).join("")}
      </div>`;
    return card;
  };

  async function load() {
    button.disabled = true;
    try {
      const job = await ArtBox.api(`/api/jobs/${jobId}`);
      heading.textContent = `${job.count} artworks analyzed`;
      const src = job.sources || {};
      const line = document.getElementById("source-line");
      // Name the method only when a feature fell back from its trained classifier.
      const fallback = ["medium", "theme", "color", "style"].filter(k => src[k] && src[k] !== "Linear Probe");
      line.hidden = !fallback.length;
      line.innerHTML = fallback.map(k =>
        `<span>${k[0].toUpperCase() + k.slice(1)}: <b>${ArtBox.escape(src[k])}</b></span>`).join("");
      grid.innerHTML = "";
      button.disabled = false;
      job.items.forEach(item => grid.append(renderCard(item)));
    } catch (error) {
      grid.innerHTML = `<div class="error-panel">${ArtBox.escape(error.message)} <a class="text-link" href="/upload.html">Upload again</a></div>`;
      button.disabled = true;
      download.hidden = true;
    }
  }

  button.addEventListener("click", async () => {
    const algorithm = sessionStorage.getItem("artbox_algorithm") || "CSP";
    button.disabled = true;
    button.innerHTML = 'Grouping artworks <span class="spinner"></span>';
    ArtBox.setStatus(status, `${algorithm} is assigning artworks to four groups. This may take up to 60 seconds…`);
    try {
      const result = await ArtBox.api("/api/group", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId, algorithm, time_limit_s: 60 })
      });
      sessionStorage.setItem("artbox_group_status", result.status);
      window.location.href = "/results.html";
    } catch (error) {
      ArtBox.setStatus(status, error.message, "error");
      button.disabled = false;
      button.innerHTML = 'Generate artwork groups <span>↗</span>';
    }
  });

  load();
})();
