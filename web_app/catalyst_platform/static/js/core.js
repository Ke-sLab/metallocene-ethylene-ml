let literatureFeatures = [];
    let trainingRanges = {};
    let allCompositeDescriptors = [];
    let modelConfigs = {};
    let verifiedSolvents = {};
    let cocatalystTypes = [];
    let cocatalystReference = "OrganoAl";
    let cocatalystReferenceMembers = [];
    let conditionPreviewTimer = null;
    let latestConditionTopRows = [];
    let asyncConditionJobs = false;

    const viewers = {
      single: { viewer: null, text: "", filename: "" },
      custom: { viewer: null, text: "", filename: "" },
      screening: { viewer: null, text: "", filename: "" }
    };

    async function loadConfig() {
      const configBox = document.getElementById("config-box");
      try {
        const res = await fetch("/api/config");
        const data = await res.json();

        if (!data.ok) {
          configBox.innerHTML = `<strong>Configuration loading failed:</strong><br>${escapeHtml(data.error || "")}`;
        }

        asyncConditionJobs = Boolean(data.async_condition_jobs);
        literatureFeatures = data.literature_features || [];
        trainingRanges = data.training_ranges || {};
        allCompositeDescriptors = data.all_composite_descriptors || [];
        modelConfigs = data.model_configs || {};
        verifiedSolvents = data.solvents || {};
        cocatalystTypes = data.cocatalyst_types || [];
        cocatalystReference = data.cocatalyst_reference || "OrganoAl";
        cocatalystReferenceMembers = data.cocatalyst_reference_members || [];
        renderDeploymentStatus(data);
        ["single", "custom", "screening"].forEach(renderChemistrySelectors);

        renderLiteratureFields("single-literature-fields", "single");
        renderConditionFields();
        renderTrainingRangePanels();
        renderObjectiveFields();
        updateCustomConditionPreview();
        renderLiteratureFields("screening-literature-fields", "screening");
        ["single", "custom", "screening"].forEach(prefix => applySolventPair(prefix));
        renderTargetFields();
        renderScreeningCompositeFields();
        renderConfig(data);
        if (asyncConditionJobs) resumeConditionJob();
      } catch (err) {
        configBox.textContent = "Configuration loading failed: " + err.message;
      }
    }

    function renderConfig(data) {
      const configBox = document.getElementById("config-box");
      const targetRows = Object.entries(data.target_descriptor_summary || {})
        .map(([targetName, items]) => {
          const descriptorText = (items || [])
            .map(item => `${escapeHtml(item.formal_name)} = ${escapeHtml(item.formula)}`)
            .join("<br>");
          return `<tr><td>${escapeHtml(targetName)}</td><td>${descriptorText}</td></tr>`;
        })
        .join("");

      configBox.innerHTML = `
        <p>Each target-specific model uses <strong>7 numerical inputs + Metal_Z + 8 cocatalyst indicator columns + 2 composite descriptors (18 features).</strong></p>
        <table class="formula-table">
          <tr><th>Target</th><th>Composite descriptors and formulas</th></tr>
          ${targetRows}
        </table>
      `;
    }

    function renderDeploymentStatus(data) {
      const box = document.getElementById("deployment-status");
      if (!box) return;
      const items = data.setup_items || [];
      box.classList.toggle("is-warning", items.length > 0);
      box.style.display = "block";
      box.innerHTML = items.length
        ? `<strong>Setup required:</strong><br>${items.map(escapeHtml).join("<br>")}`
        : data.library_mode === "public_examples"
          ? `Public example library: ${Number(data.row_count)} real structures. Example ID: S01-Hf-H-H-H-H-Me.`
          : `Local library: ${Number(data.row_count)} structures.`;
    }

    function renderChemistrySelectors(prefix) {
      const box = document.getElementById(`${prefix}-chemistry-fields`);
      if (!box) return;
      const solventOptions = ["Custom", ...Object.keys(verifiedSolvents)];
      box.innerHTML = `
        <div class="field"><label for="${prefix}-cocatalyst-type">Cocatalyst Type</label>
          <select id="${prefix}-cocatalyst-type" required><option value="">Select cocatalyst...</option>
          ${[...cocatalystTypes, ...cocatalystReferenceMembers].map(v=>`<option value="${escapeHtml(v)}">${escapeHtml(({"Al(i-Pr)3":"Al(i-Pr)₃","AlEtCl2":"AlEtCl₂","AlEt2Cl":"AlEt₂Cl"})[v] || v)}</option>`).join("")}
          </select>
        </div>
        <div class="field"><label for="${prefix}-solvent-type">Solvent Type</label>
          <select id="${prefix}-solvent-type" required>${solventOptions.map(v=>`<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("")}</select>
        </div>`;
      document.getElementById(`${prefix}-solvent-type`).addEventListener("change", () => applySolventPair(prefix, true));
    }

    function collectChemistry(prefix) {
      return {
        cocatalyst_type: document.getElementById(`${prefix}-cocatalyst-type`)?.value || "",
        solvent_type: document.getElementById(`${prefix}-solvent-type`)?.value || "Custom"
      };
    }

    function applySolventPair(prefix, selectionChanged = false) {
      const select = document.getElementById(`${prefix}-solvent-type`);
      if (!select) return;
      const row = verifiedSolvents[select.value];
      if (prefix === "custom") {
        for (const key of ["SolventMolarMass", "SolventDensity"]) {
          const el = Array.from(document.querySelectorAll("#custom-condition-fields .condition-row")).find(item=>item.dataset.key===key);
          if (!el) continue;
          const mode = el.querySelector(".condition-mode");
          const value = el.querySelector(".condition-value");
          const reference = row ? row[key] : null;
          const isCurated = reference !== null && reference !== undefined;
          mode.disabled = isCurated;
          value.readOnly = isCurated;
          if (isCurated) {
            mode.value = "fixed";value.value = reference;
            el.classList.remove("is-range");
            el.querySelector(".condition-fixed-block").style.display="block";
            el.querySelector(".condition-range-block").style.display="none";
          } else if (selectionChanged) {
            value.value = "";
            el.querySelector(".condition-min").value = "";
            el.querySelector(".condition-max").value = "";
          }
        }
        document.querySelectorAll("#custom-condition-fields .condition-row").forEach(updateConditionRowTrainingState);
        updateCustomConditionPreview();
      } else {
        document.querySelectorAll(`#${prefix}-literature-fields input[data-key]`).forEach(input => {
          if (!["SolventMolarMass", "SolventDensity"].includes(input.dataset.key)) return;
          const reference = row ? row[input.dataset.key] : null;
          input.readOnly = reference !== null && reference !== undefined;
          if (input.readOnly) input.value = reference;
          else if (selectionChanged) input.value = "";
          updateNumericTrainingState(input);
        });
      }
    }

    const domainLabels = {
      not_assessed: "Not Assessed",
      within_checked_ranges: "Within Range",
      outside_checked_support: "Outside Range",
      partially_assessed: "Partially Assessed"
    };

    function renderDomain(prefix, data) {
      const box = document.getElementById(`${prefix}-domain`);
      if (!box) return;
      const domain = data.domain || {};
      const status = String(domain.status || "not_assessed");
      box.classList.toggle("is-checked", status === "within_checked_ranges");
      box.classList.toggle("is-outside", status === "outside_checked_support");
      const detail = domain.warnings || "";
      box.innerHTML = `<span class="domain-title">Condition Range</span>
        <span class="domain-state" title="${escapeHtml(detail)}">${escapeHtml(domainLabels[status] || "Not Assessed")}</span>
        ${status === "outside_checked_support" && detail ? `<details class="domain-details"><summary>Details</summary>${escapeHtml(detail)}</details>` : ""}
        <div class="prediction-disclaimer">Model estimates; prediction intervals are not calibrated.</div>`;
      box.style.display = "block";
    }

    function renderTrainingRangePanels() {
      const rows = literatureFeatures.map(item => {
        const range = trainingRanges[item.key];
        const valid = range && Number.isFinite(Number(range.min)) && Number.isFinite(Number(range.max));
        const lo = valid ? String(Number(Number(range.min).toPrecision(6))) : "—";
        const hi = valid ? String(Number(Number(range.max).toPrecision(6))) : "—";
        const bounds = valid ? `${escapeHtml(lo)} – ${escapeHtml(hi)} ${escapeHtml(range.unit || item.unit || "")}` : "Not available";
        return `<tr><td>${escapeHtml(item.label || item.key)}</td><td>${bounds}</td></tr>`;
      }).join("");
      ["single", "custom", "screening"].forEach(prefix => {
        const box = document.getElementById(`${prefix}-training-ranges`);
        if (!box) return;
        box.innerHTML = `<details class="training-ranges-panel"><summary>Training Ranges</summary>
          <div class="training-ranges-table-wrap"><table class="training-ranges-table">
          <thead><tr><th>Numerical input</th><th>Observed range</th></tr></thead><tbody>${rows}</tbody>
          </table></div></details>`;
      });
    }

    function setMetalZ(prefix, metalZ, metal = "") {
      const field = document.getElementById(`${prefix}-metal-z`);
      if (!field) return;
      const n = Number(metalZ);
      field.value = metalZ !== null && metalZ !== undefined && metalZ !== "" && Number.isFinite(n)
        ? String(n) : "";
      field.title = field.value ? `${metal || "Metal"}: atomic number ${field.value}` : "Select or upload a structure";
    }

    function metalZField(prefix) {
      return `<div class="field metal-z-field">
        <label for="${prefix}-metal-z">Metal_Z</label>
        <input id="${prefix}-metal-z" type="number" step="1" readonly placeholder="Auto from structure" aria-label="Automatically detected metal atomic number">
        ${prefix === "screening" ? '<div id="screening-metal-status" class="metal-status" role="status" aria-live="polite"></div>' : ""}
      </div>`;
    }

    function updateNumericTrainingState(input) {
      if (!input || !input.dataset || !input.dataset.key) return;
      const range = trainingRanges[input.dataset.key];
      const value = input.value.trim();
      const number = Number(value);
      const outside = Boolean(range && value !== "" && Number.isFinite(number) && (number < range.min || number > range.max));
      input.classList.toggle("training-outside", outside);
      // Outside the training range is an advisory status, not an invalid form value.
      input.closest(".field")?.classList.toggle("is-outside-range", outside);
      input.title = outside ? `Outside training range: ${range.min}–${range.max} ${range.unit || ""}` : "";
    }

    function updateConditionRowTrainingState(row) {
      if (!row) return;
      const key = row.dataset.key;
      const isRange = row.querySelector(".condition-mode")?.value === "range";
      let outside = false;
      for (const input of row.querySelectorAll(".condition-value, .condition-min, .condition-max")) {
        input.dataset.key = key;
        const active = isRange ? input.matches(".condition-min, .condition-max") : input.matches(".condition-value");
        if (active) {
          updateNumericTrainingState(input);
          outside ||= input.classList.contains("training-outside");
        } else {
          input.classList.remove("training-outside");
          input.title = "";
        }
      }
      row.classList.toggle("is-outside-range", outside);
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function safeId(prefix, index) {
      return `${prefix}-input-${index}`;
    }

    function renderLiteratureFields(containerId, prefix) {
      const box = document.getElementById(containerId);
      box.innerHTML = literatureFeatures.map((item, index) => {
        const id = safeId(prefix + "-lit", index);
        return `
          <div class="field">
            <label for="${id}">
              ${escapeHtml(item.label || item.key)}
              ${item.unit ? `<span class="hint">(${escapeHtml(item.unit)})</span>` : ""}
            </label>
            <input id="${id}" data-key="${escapeHtml(item.key)}" type="number" step="any" value="${escapeHtml(item.default || "")}" required>
          </div>
        `;
      }).join("") + metalZField(prefix);
      box.querySelectorAll("input[data-key]").forEach(input => {
        input.addEventListener("input", () => updateNumericTrainingState(input));
        updateNumericTrainingState(input);
      });
    }

    function collectLiterature(prefix) {
      const payload = {};
      document.querySelectorAll(`#${prefix}-literature-fields input[data-key]`).forEach(input => {
        payload[input.dataset.key] = input.value;
      });
      return payload;
    }

    function collectComposite(containerId) {
      const payload = {};
      document.querySelectorAll(`#${containerId} input[data-key]`).forEach(input => {
        payload[input.dataset.key] = input.value;
      });
      return payload;
    }

    function showError(prefix, message) {
      const errorBox = document.getElementById(`${prefix}-error`);
      if (!errorBox) return;
      errorBox.style.display = "block";
      errorBox.textContent = message;
      const resultBox = document.getElementById(`${prefix}-result`);
      if (resultBox) resultBox.style.display = "none";
    }

    function clearError(prefix) {
      const errorBox = document.getElementById(`${prefix}-error`);
      if (!errorBox) return;
      errorBox.style.display = "none";
      errorBox.textContent = "";
    }

    function getCustomScopeType() { return "structure"; }
