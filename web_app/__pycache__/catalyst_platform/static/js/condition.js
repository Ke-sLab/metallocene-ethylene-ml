function renderConditionFields() {
      const box = document.getElementById("custom-condition-fields");
      box.innerHTML = literatureFeatures.map((item, index) => {
        const prefix = `cond-${index}`;
        return `
          <div class="condition-row" data-key="${escapeHtml(item.key)}">
            <div class="condition-main-block">
              <label>${escapeHtml(item.label || item.key)} ${item.unit ? `<span class="hint">(${escapeHtml(item.unit)})</span>` : ""}</label>
              <select class="condition-mode">
                <option value="fixed">Fixed value</option>
                <option value="range">Range</option>
              </select>
            </div>
            <div class="condition-fixed-block">
              <label for="${prefix}-value">Value</label>
              <input id="${prefix}-value" class="condition-value" type="number" step="any" value="${escapeHtml(item.default || "")}">
            </div>
            <div class="condition-range-block" style="display:none;">
              <div class="condition-range">
                <div><label for="${prefix}-min">Min</label><input id="${prefix}-min" class="condition-min" type="number" step="any"></div>
                <div><label for="${prefix}-max">Max</label><input id="${prefix}-max" class="condition-max" type="number" step="any"></div>
                <div><label for="${prefix}-points">Points</label><input id="${prefix}-points" class="condition-points" type="number" min="2" max="50" step="1" value="3"></div>
              </div>
            </div>
          </div>
        `;
      }).join("") + `<div class="condition-metal-field">${metalZField("custom")}</div>`;
      box.querySelectorAll(".condition-row").forEach(updateConditionRowTrainingState);

      document.querySelectorAll(".condition-mode").forEach(select => {
        select.addEventListener("change", () => {
          const row = select.closest(".condition-row");
          const isRange = select.value === "range";
          row.classList.toggle("is-range", isRange);
          row.querySelector(".condition-fixed-block").style.display = isRange ? "none" : "block";
          row.querySelector(".condition-range-block").style.display = isRange ? "block" : "none";
          updateConditionRowTrainingState(row);
          updateCustomConditionPreview();
        });
      });
      document.querySelectorAll("#custom-condition-fields input").forEach(input => {
        input.addEventListener("input", () => {
          updateConditionRowTrainingState(input.closest(".condition-row"));
          scheduleConditionPreviewOnly();
        });
      });
    }

    function collectConditionSpecs() {
      const specs = {};
      document.querySelectorAll("#custom-condition-fields .condition-row").forEach(row => {
        const key = row.dataset.key;
        const mode = row.querySelector(".condition-mode").value;
        if (mode === "range") {
          specs[key] = {
            mode: "range",
            min: row.querySelector(".condition-min").value,
            max: row.querySelector(".condition-max").value,
            points: row.querySelector(".condition-points").value
          };
        } else {
          specs[key] = {
            mode: "fixed",
            value: row.querySelector(".condition-value").value
          };
        }
      });
      return specs;
    }

    function estimateConditionCount() {
      let count = 1;
      document.querySelectorAll("#custom-condition-fields .condition-row").forEach(row => {
        const mode = row.querySelector(".condition-mode").value;
        if (mode === "range") {
          const points = Math.max(2, Number.parseInt(row.querySelector(".condition-points").value || "3", 10));
          count *= points;
        }
      });
      return count;
    }

    function scheduleConditionPreviewOnly() {
      window.clearTimeout(conditionPreviewTimer);
      conditionPreviewTimer = window.setTimeout(updateCustomConditionPreview, 300);
    }

    function collectCustomConditionPayload(includeObjectives = false) {
      const scopeType = getCustomScopeType();
      const payload = {
        scope_type: scopeType,
        condition_specs: collectConditionSpecs(),
        top_n: document.getElementById("custom-top-n").value,
        ...collectChemistry("custom")
      };
      payload.structure_name = document.getElementById("custom-structure-name").value;
      if (includeObjectives) {
        payload.objectives = collectObjectives();
      }
      return payload;
    }

    let conditionPreviewController = null;
    async function updateCustomConditionPreview() {
      if (conditionPreviewController) conditionPreviewController.abort();
      const controller = new AbortController();
      conditionPreviewController = controller;
      const previewBox = document.getElementById("custom-scope-preview");
      try {
        const payload = collectCustomConditionPayload(false);
        const res = await fetch("/api/condition_scope_preview", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload),
          signal: controller.signal
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          setMetalZ("custom", null);
          const localConditions = estimateConditionCount();
          previewBox.innerHTML = `
            <div class="condition-summary-grid">
              <div class="condition-summary-item">
                <span class="condition-summary-label">Catalyst structures</span>
                <span class="condition-summary-value">0</span>
              </div>
              <div class="condition-summary-item">
                <span class="condition-summary-label">Condition combinations</span>
                <span class="condition-summary-value">${escapeHtml(localConditions)}</span>
              </div>
              <div class="condition-summary-item">
                <span class="condition-summary-label">Total prediction rows</span>
                <span class="condition-summary-value">0</span>
              </div>
            </div>
            <div class="hint" style="margin-top:8px;">${escapeHtml(data.error || "Scope preview is not available yet.")}</div>
          `;
          return;
        }
        setMetalZ("custom", data.metal_z, data.metal);
        const conditionCount = data.condition_count || estimateConditionCount();
        const totalRows = data.total_model_rows || (Number(data.matched_count || 0) * Number(conditionCount || 0));
        const warning = totalRows > Number(data.max_model_rows || 200000)
          ? `<div class="hint" style="margin-top:8px;color:#991b1b;">Warning: generated rows exceed the safety limit. Reduce the scope or grid points.</div>`
          : "";
        previewBox.innerHTML = `
          <div class="condition-summary-grid">
            <div class="condition-summary-item">
              <span class="condition-summary-label">Catalyst structures</span>
              <span class="condition-summary-value">${escapeHtml(data.matched_count || 0)}</span>
              <span class="condition-summary-subvalue">/ ${escapeHtml(data.total_count || 0)}</span>
            </div>
            <div class="condition-summary-item">
              <span class="condition-summary-label">Condition combinations</span>
              <span class="condition-summary-value">${escapeHtml(conditionCount)}</span>
            </div>
            <div class="condition-summary-item">
              <span class="condition-summary-label">Total prediction rows</span>
              <span class="condition-summary-value">${escapeHtml(totalRows)}</span>
              <span class="condition-summary-subvalue">/ ${escapeHtml(data.max_model_rows || 200000)}</span>
            </div>
          </div>
          ${warning}
        `;
      } catch (err) {
        if (err.name !== "AbortError") previewBox.textContent = "Preview failed: " + err.message;
      }
    }

    function renderObjectiveFields() {
      const box = document.getElementById("custom-objective-fields");
      box.innerHTML = Object.entries(modelConfigs).map(([key, cfg], index) => {
        const targetId = `custom-objective-target-${index}`;
        return `
          <div class="objective-row" data-target="${escapeHtml(key)}">
            <div>
              <label>${escapeHtml(cfg.display_name || key)}</label>
              <div class="hint">${escapeHtml(cfg.real_unit || "unitless")}</div>
            </div>
            <div>
              <label>Preference</label>
              <select class="objective-mode">
                <option value="maximize">As high as possible</option>
                <option value="minimize">As low as possible</option>
                <option value="target">Close to target</option>
                <option value="ignore">Do not care</option>
              </select>
            </div>
            <div>
              <label for="${targetId}">Target value</label>
              <input id="${targetId}" class="objective-target" type="number" step="any" placeholder="optional" style="display:none;">
            </div>
          </div>
        `;
      }).join("");

      document.querySelectorAll(".objective-mode").forEach(select => {
        select.addEventListener("change", () => {
          const row = select.closest(".objective-row");
          row.querySelector(".objective-target").style.display = select.value === "target" ? "block" : "none";
        });
      });
    }

    function collectObjectives() {
      const objectives = {};
      document.querySelectorAll("#custom-objective-fields .objective-row").forEach(row => {
        objectives[row.dataset.target] = {
          mode: row.querySelector(".objective-mode").value,
          target_value: row.querySelector(".objective-target").value
        };
      });
      return objectives;
    }

    function renderCustomExplorationResults(data) {
      latestConditionTopRows = data.top_rows || [];
      const summaryBox = document.getElementById("custom-batch-summary");
      const downloadBtn = document.getElementById("custom-download-csv-btn");
      const tableBox = document.getElementById("custom-results-table");

      summaryBox.innerHTML = `
        <div><strong>Catalyst structures:</strong> ${escapeHtml(data.catalyst_count)}</div>
        <div><strong>Condition combinations:</strong> ${escapeHtml(data.condition_count)}</div>
        <div><strong>Total prediction rows:</strong> ${escapeHtml(data.total_model_rows)}</div>
      `;
      summaryBox.style.display = "block";
      const domainBox = document.getElementById("custom-domain");
      if (domainBox) {
        const summary = data.domain_summary || {};
        const labels = Object.entries(summary).map(([key, count]) =>
          `<span class="domain-count" title="${escapeHtml(key)}">${escapeHtml(domainLabels[key] || "Not Assessed")}: ${escapeHtml(count)}</span>`
        ).join("");
        domainBox.style.display = "block";
        domainBox.innerHTML = `<span class="domain-title">Condition Range</span>${labels || '<span class="domain-state">Not Assessed</span>'}
          <div class="prediction-disclaimer">Model estimates; prediction intervals are not calibrated.</div>`;
      }
      downloadBtn.href = data.download_url || "#";
      downloadBtn.style.display = data.download_url ? "inline-block" : "none";

      renderConditionResultsTable(latestConditionTopRows);
    }

function renderConditionResultsTable(rows) {
      const tableBox = document.getElementById("custom-results-table");
      if (!rows || rows.length === 0) {
        tableBox.innerHTML = "<p class='hint'>No top rows returned.</p>";
        return;
      }
      const conditionKeys = literatureFeatures.map(item => item.key);
      const targetNames = Object.values(modelConfigs).map(cfg => cfg.display_name);
      const header = `
        <tr>
          <th>Rank</th><th>Structure</th><th>Score</th><th>Condition Range</th><th>Condition</th>
          ${targetNames.map(name => `<th>${escapeHtml(name)}</th>`).join("")}
          ${conditionKeys.map(key => `<th>${escapeHtml(key)}</th>`).join("")}
        </tr>
      `;
      const body = rows.map(row => {
        const score = row.overall_score === null || row.overall_score === undefined ? "N/A" : Number(row.overall_score).toFixed(4);
        return `
          <tr data-structure="${escapeHtml(row.structure)}">
            <td>${escapeHtml(row.rank)}</td>
            <td>${escapeHtml(row.structure)}</td>
            <td>${escapeHtml(score)}</td>
            <td title="${escapeHtml(row.domain_warnings || "")}">${escapeHtml(domainLabels[row.domain_status] || "Not Assessed")}</td>
            <td>${escapeHtml(row.condition_index)}</td>
            ${targetNames.map(name => {
              const pred = row.predictions[name];
              if (!pred) return "<td>N/A</td>";
              return `<td>${Number(pred.real).toFixed(6)} ${escapeHtml(pred.unit || "")}</td>`;
            }).join("")}
            ${conditionKeys.map(key => `<td>${Number(row.conditions[key]).toFixed(6)}</td>`).join("")}
          </tr>
        `;
      }).join("");
      tableBox.innerHTML = `<div class="results-table-wrap"><table class="results-table">${header}${body}</table></div>`;
    }

    // Persistent task submission for multi-user servers. Only the bearer access
    // token returned to this browser may read a job status and download its CSV.
    const CONDITION_JOB_SESSION_KEY = "catalyst_condition_job_v19";
    let conditionJobPollActive = false;

    function setConditionJobMessage(message) {
      const box = document.getElementById("custom-job-status");
      if (box) box.textContent = message;
    }

    async function pollConditionJob(jobId, token) {
      if (conditionJobPollActive) return;
      conditionJobPollActive = true;
      const button = document.getElementById("custom-run-btn");
      button.disabled = true;
      button.textContent = "Screening queued / running...";
      try {
        while (true) {
          const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
            headers: {"X-Job-Token": token}, cache: "no-store"
          });
          const status = await response.json();
          if (!response.ok || !status.ok) {
            throw new Error(status.error || `Job check returned HTTP ${response.status}`);
          }
          if (status.status === "queued") {
            setConditionJobMessage(`Waiting in queue · position ${status.queue_position || "?"}. You may keep the page open.`);
          } else if (status.status === "running") {
            setConditionJobMessage("Predicting in a background worker. Other users can continue using the website.");
          } else if (status.status === "completed") {
            renderCustomExplorationResults(status.result);
            setConditionJobMessage("Screening completed. Full CSV is ready to download.");
            sessionStorage.removeItem(CONDITION_JOB_SESSION_KEY);
            return;
          } else if (status.status === "failed") {
            sessionStorage.removeItem(CONDITION_JOB_SESSION_KEY);
            throw new Error(status.error || "Screening worker failed.");
          }
          await new Promise(resolve => setTimeout(resolve, 2000));
        }
      } catch (err) {
        // Preserve the task credential for refresh/retry if the network is lost.
        setConditionJobMessage("Job status unavailable; refresh this page to reconnect.");
        showError("custom", "Screening job: " + err.message);
      } finally {
        conditionJobPollActive = false;
        button.disabled = false;
        button.textContent = "Run Condition-Space Screening";
      }
    }

    function resumeConditionJob() {
      if (conditionJobPollActive) return;
      try {
        const saved = JSON.parse(sessionStorage.getItem(CONDITION_JOB_SESSION_KEY) || "null");
        if (saved && saved.id && saved.token) pollConditionJob(saved.id, saved.token);
      } catch (err) {
        sessionStorage.removeItem(CONDITION_JOB_SESSION_KEY);
      }
    }

    async function runConditionExploration(event) {
      event.preventDefault();
      const button = document.getElementById("custom-run-btn");
      button.disabled = true;
      button.textContent = "Submitting...";
      clearError("custom");
      try {
        const payload = collectCustomConditionPayload(true);
        const endpoint = asyncConditionJobs ? "/api/jobs/condition_explore" : "/api/predict/condition_explore";
        const res = await fetch(endpoint, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showError("custom", data.error || "Condition-space screening failed.");
          return;
        }
        if (asyncConditionJobs) {
          sessionStorage.setItem(CONDITION_JOB_SESSION_KEY, JSON.stringify({id: data.job_id, token: data.job_token}));
          setConditionJobMessage("Task accepted. Waiting for the screening worker...");
          await pollConditionJob(data.job_id, data.job_token);
        } else {
          renderCustomExplorationResults(data);
        }
      } catch (err) {
        showError("custom", "Request failed: " + err.message);
      } finally {
        if (!conditionJobPollActive) {
          button.disabled = false;
          button.textContent = "Run Condition-Space Screening";
        }
      }
    }

    async function loadCustomExactStructure() {
      const name = document.getElementById("custom-structure-name").value;
      await loadCustomStructureByName(name);
      updateCustomConditionPreview();
    }

    async function loadCustomStructureByName(name) {
      if (!name) {
        showError("custom", "Please enter or select a Structure name.");
        return;
      }
      clearError("custom");
      try {
        const res = await fetch("/api/structure", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({ structure_name: name })
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showError("custom", data.error || "Structure loading failed.");
          return;
        }
        document.getElementById("custom-meta").innerHTML = `
          <div><strong>Matched Structure:</strong> ${escapeHtml(data.matched_structure)}</div>
          <div><strong>Matched XYZ file:</strong> ${escapeHtml(data.xyz_filename || "")}</div>
          <div><strong>Metal Center (XYZ):</strong> ${escapeHtml(data.metal || "")} (Metal_Z = ${escapeHtml(data.metal_z || "")})</div>
        `;
        document.getElementById("custom-meta").style.display = "block";
        setMetalZ("custom", data.metal_z, data.metal);
        render3DStructure("custom", data.xyz_filename || "", data.xyz_text || "");
      } catch (err) {
        showError("custom", "Request failed: " + err.message);
      }
    }
