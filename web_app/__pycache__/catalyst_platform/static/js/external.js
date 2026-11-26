function renderAllCompositeFields(containerId, prefix) {
      const box = document.getElementById(containerId);
      box.innerHTML = allCompositeDescriptors.map((item, index) => {
        const id = safeId(prefix + "-comp", index);
        return `<div class="field"><label for="${id}">${escapeHtml(item.name)}</label><input id="${id}" data-key="${escapeHtml(item.name)}" type="number" step="any" required></div>`;
      }).join("");
    }

    function getRequiredCompositeDescriptorsForTargets(targets) {
      const required = [];
      const seen = new Set();
      targets.forEach(targetKey => {
        const cfg = modelConfigs[targetKey] || {};
        (cfg.composite_display || []).forEach(item => {
          if (!seen.has(item.formal_name)) {
            seen.add(item.formal_name);
            required.push(item);
          }
        });
      });
      return required;
    }

    function renderScreeningCompositeFields() {
      const box = document.getElementById("screening-composite-fields");
      const selectedTargets = getSelectedTargets();
      if (selectedTargets.length === 0) {
        box.innerHTML = "<p class='hint'>Select at least one target to show the required composite descriptor inputs.</p>";
        return;
      }
      const descriptors = getRequiredCompositeDescriptorsForTargets(selectedTargets);
      box.innerHTML = descriptors.map((item, index) => {
        const id = safeId("screening-comp", index);
        return `<div class="field"><label for="${id}">${escapeHtml(item.formal_name)}</label><input id="${id}" data-key="${escapeHtml(item.formal_name)}" type="number" step="any" required></div>`;
      }).join("");
    }

    function renderTargetFields() {
      const box = document.getElementById("screening-target-fields");
      box.innerHTML = Object.entries(modelConfigs).map(([key, cfg], index) => {
        const id = `screening-target-${index}`;
        return `<label class="target-option" for="${id}"><input id="${id}" type="checkbox" data-target="${escapeHtml(key)}" checked><span><strong>${escapeHtml(cfg.display_name || key)}</strong></span></label>`;
      }).join("");
      document.querySelectorAll("#screening-target-fields input[type='checkbox']").forEach(input => input.addEventListener("change", renderScreeningCompositeFields));
    }

    function getSelectedTargets() {
      return Array.from(document.querySelectorAll("#screening-target-fields input[type='checkbox']:checked")).map(input => input.dataset.target);
    }

    document.querySelectorAll(".tab-button").forEach(button => {
      button.addEventListener("click", () => {
        const target = button.dataset.tab;
        document.querySelectorAll(".tab-button").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach(panel => panel.classList.remove("active"));
        button.classList.add("active");
        document.getElementById(target).classList.add("active");
      });
    });

    document.getElementById("single-load-structure-btn").addEventListener("click", loadSingleStructure);
    document.getElementById("single-structure-name").addEventListener("input", () => setMetalZ("single", null));
    document.getElementById("single-form").addEventListener("submit", async event => {
      event.preventDefault();
      const button = document.getElementById("single-predict-btn");
      button.disabled = true;
      button.textContent = "Predicting...";
      clearError("single");
      try {
        const payload = {...collectLiterature("single"), ...collectChemistry("single")};
        payload.structure_name = document.getElementById("single-structure-name").value;
        const res = await fetch("/api/predict/library", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
        const data = await res.json();
        if (!res.ok || !data.ok) { showError("single", data.error || "Prediction failed."); return; }
        document.getElementById("single-meta").innerHTML = `<div><strong>Matched Structure:</strong> ${escapeHtml(data.matched_structure)}</div><div><strong>Matched XYZ file:</strong> ${escapeHtml(data.xyz_filename || "")}</div><div><strong>Metal Center (XYZ):</strong> ${escapeHtml(data.metal || "")} (Metal_Z = ${escapeHtml(data.metal_z || "")})</div>`;
        document.getElementById("single-meta").style.display = "block";
        setMetalZ("single", data.metal_z, data.metal);
        renderPredictions("single", data);
      } catch (err) { showError("single", "Request failed: " + err.message); }
      finally { button.disabled = false; button.textContent = "Predict All"; }
    });

    document.getElementById("custom-load-structure-btn").addEventListener("click", loadCustomExactStructure);
    document.getElementById("custom-structure-name").addEventListener("input", () => {
      setMetalZ("custom", null);
      scheduleConditionPreviewOnly();
    });
    document.getElementById("custom-form").addEventListener("submit", runConditionExploration);

    document.getElementById("screening-choose-file-btn").addEventListener("click", () => document.getElementById("screening-xyz-file").click());
    document.getElementById("screening-xyz-file").addEventListener("change", event => handleLocalXyzFile("screening", event.target.files[0]));
    document.getElementById("screening-select-all-targets").addEventListener("click", () => { document.querySelectorAll("#screening-target-fields input[type='checkbox']").forEach(input => input.checked = true); renderScreeningCompositeFields(); });
    document.getElementById("screening-clear-targets").addEventListener("click", () => { document.querySelectorAll("#screening-target-fields input[type='checkbox']").forEach(input => input.checked = false); renderScreeningCompositeFields(); });
    document.getElementById("screening-form").addEventListener("submit", async event => {
      event.preventDefault();
      const button = document.getElementById("screening-predict-btn");
      button.disabled = true;
      button.textContent = "Predicting...";
      clearError("screening");
      try {
        const selectedTargets = getSelectedTargets();
        if (selectedTargets.length === 0) { showError("screening", "Please select at least one prediction target."); return; }
        if (!viewers.screening.metal || !viewers.screening.text) {
          showError("screening", "Upload a valid XYZ file and wait until the metal has been identified automatically."); return;
        }
        const payload = { targets: selectedTargets, ...collectLiterature("screening"), ...collectChemistry("screening"), ...collectComposite("screening-composite-fields"), xyz_text: viewers.screening.text || "" };
        const res = await fetch("/api/predict/manual", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
        const data = await res.json();
        if (!res.ok || !data.ok) { showError("screening", data.error || "Prediction failed."); return; }
        renderPredictions("screening", data);
      } catch (err) { showError("screening", "Request failed: " + err.message); }
      finally { button.disabled = false; button.textContent = "Predict Selected Targets"; }
    });

    loadConfig();
