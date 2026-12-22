(() => {
  const jobId = ArtBox.jobId();
  const banner = document.getElementById("result-banner");
  const metricsSection = document.getElementById("metrics-section");
  const groupsContainer = document.getElementById("groups-container");
  const groupsCount = document.getElementById("groups-count");
  const download = document.getElementById("download-features");
  const downloadGrouping = document.getElementById("download-grouping");
  if (!jobId) { window.location.replace("/upload.html"); return; }
  download.href = `/api/jobs/${jobId}/features.csv`;
  downloadGrouping.href = `/api/jobs/${jobId}/grouping.csv`;

  const metric = (label, value, note) => `
    <div class="metric-card"><span>${label}</span><strong>${value}</strong><small>${note || ""}</small></div>`;

  function renderGroup(group) {
    const summary = group.summary || {};
    const chips = !group.size ? "" : ["medium", "theme", "color", "style"].map(key => {
      const value = summary[key] || "No artworks assigned";
      return `<span class="summary-chip">${key}: ${ArtBox.escape(value)}</span>`;
    }).join("");
    const artworks = group.items?.length ? group.items.map(item => `
      <article class="group-artwork">
        <button type="button" class="view"><img loading="lazy" src="${ArtBox.escape(item.image_url)}" alt="${ArtBox.escape(item.filename)}"></button>
        <div><strong>${ArtBox.escape(item.filename)}</strong><small>${ArtBox.escape(item.medium)} · ${ArtBox.escape(item.theme)}</small></div>
      </article>`).join("") : '<div class="empty-group">No artworks were assigned to this group by the selected algorithm.</div>';
    return `<article class="group-card">
      <header class="group-header"><div class="group-title"><span class="group-number">${String(group.group_id).padStart(2,"0")}</span><h3>Group ${group.group_id}</h3></div><span class="group-size">${group.size} artwork${group.size === 1 ? "" : "s"}</span></header>
      <div class="group-summary">${chips}</div><div class="group-artworks">${artworks}</div>
    </article>`;
  }

  async function load() {
    try {
      const job = await ArtBox.api(`/api/jobs/${jobId}`);
      const result = job.grouping;
      if (!result) {
        banner.className = "result-banner warning";
        banner.innerHTML = '<span class="banner-icon">!</span><div><strong>No grouping result is available yet.</strong><p>Return to the feature extraction page and generate the groups.</p></div>';
        groupsContainer.innerHTML = '<div class="error-panel">No results have been generated. <a class="text-link" href="/features.html">Return to features</a></div>';
        return;
      }

      downloadGrouping.hidden = !result.groups?.length;
      const metrics = result.metrics || {};
      const valid = Boolean(metrics.valid);
      banner.className = `result-banner ${valid ? "success" : "warning"}`;
      banner.innerHTML = `<span class="banner-icon">${valid ? "✓" : "!"}</span><div><strong>${ArtBox.escape(result.algorithm)} · ${!result.groups?.length ? "No grouping returned" : valid ? "Valid grouping returned" : "Grouping returned with a constraint warning"}</strong><p>${ArtBox.escape(result.message || "Grouping complete.")}</p></div>`;

      metricsSection.hidden = false;
      metricsSection.innerHTML = [
        metric("GROUPING TECHNIQUE", result.algorithm, "Selected for this run"),
        metric("EXECUTION TIME", `${Number(metrics.runtime_s ?? 0).toFixed(4)} s`, "Measured for this run"),
        metric("GROUPING QUALITY", metrics.quality == null ? "—" : Number(metrics.quality).toFixed(4), "Average pairwise similarity"),
        metric("CONSTRAINT VIOLATIONS", metrics.violations ?? "—", `C2: ${metrics.C2 ?? "—"} · C3: ${metrics.C3 ?? "—"}`)
      ].join("");

      groupsCount.textContent = (result.groups || []).length;
      if (result.groups?.length) groupsContainer.innerHTML = result.groups.map(renderGroup).join("");
      else groupsContainer.innerHTML = `<div class="error-panel">${ArtBox.escape(result.message || "No valid grouping was found.")}</div>`;
    } catch (error) {
      download.hidden = downloadGrouping.hidden = true;
      banner.className = "result-banner warning";
      banner.innerHTML = `<span class="banner-icon">!</span><div><strong>Could not load the results.</strong><p>${ArtBox.escape(error.message)}</p></div>`;
      groupsContainer.innerHTML = '<div class="error-panel">The session may have expired. <a class="text-link" href="/upload.html">Upload images again</a>.</div>';
    }
  }
  load();
})();
