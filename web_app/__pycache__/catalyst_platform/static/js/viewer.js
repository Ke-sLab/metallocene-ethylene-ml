function renderPredictions(prefix, data) {
      const resultBox = document.getElementById(`${prefix}-result`);
      const empty = document.getElementById(`${prefix}-empty`);
      resultBox.innerHTML = Object.entries(data.predictions || {}).map(([name, pred]) => renderPredictionBlock(name, pred)).join("");
      resultBox.style.display = "block";
      renderDomain(prefix, data);
      if (empty) empty.style.display = "none";
      if (data.xyz_text) render3DStructure(prefix, data.xyz_filename || "current_structure.xyz", data.xyz_text || "");
    }

    function renderPredictionBlock(name, pred) {
      return `
        <div class="model-block">
          <div class="model-name">${escapeHtml(name)}</div>
          <div class="result-row"><div class="result-label">${escapeHtml(pred.ln_label)}</div><div class="result-value">${Number(pred.ln_value).toFixed(6)}</div></div>
          <div class="result-row"><div class="result-label">${escapeHtml(pred.real_label)}</div><div class="result-value">${Number(pred.real_value).toFixed(6)} ${escapeHtml(pred.real_unit || "")}</div></div>
        </div>
      `;
    }

    function render3DStructure(prefix, filename, xyzText) {
      const details = document.getElementById(`${prefix}-structure-details`);
      const meta = document.getElementById(`${prefix}-structure-meta`);
      const viewerDiv = document.getElementById(`${prefix}-mol-viewer`);
      viewers[prefix].filename = filename || "current_structure.xyz";
      viewers[prefix].text = xyzText || "";
      meta.innerHTML = `<strong>File:</strong> ${escapeHtml(viewers[prefix].filename)}`;
      details.style.display = "block";
      details.open = true;
      updateDownloadLink(prefix);
      const emptyViewer = document.getElementById(`${prefix}-viewer-empty`);
      if (emptyViewer) emptyViewer.style.display = viewers[prefix].text ? "none" : "block";

      if (!viewers[prefix].text) {
        viewerDiv.innerHTML = "<p class='hint'>No XYZ content was loaded.</p>";
        return;
      }
      if (typeof $3Dmol === "undefined") {
        viewerDiv.innerHTML = "<p class='hint'>3Dmol.js was not loaded. Please check internet access or use a local 3Dmol.js file.</p>";
        return;
      }
      viewerDiv.innerHTML = "";
      viewers[prefix].viewer = $3Dmol.createViewer(viewerDiv, { backgroundColor: "white" });
      viewers[prefix].viewer.addModel(viewers[prefix].text, "xyz");
      viewers[prefix].viewer.setStyle({}, { stick: { radius: 0.16 }, sphere: { scale: 0.26 } });
      viewers[prefix].viewer.zoomTo();
      viewers[prefix].viewer.render();
      viewers[prefix].viewer.resize();
    }

    function updateDownloadLink(prefix) {
      const link = document.getElementById(`${prefix}-download-link`);
      if (!viewers[prefix].text) {
        link.style.display = "none";
        link.removeAttribute("href");
        return;
      }
      const blob = new Blob([viewers[prefix].text], { type: "chemical/x-xyz;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      link.href = url;
      link.download = viewers[prefix].filename || "current_structure.xyz";
      link.style.display = "inline-block";
    }

    function setExternalMetal(metal, atomicNumber, message) {
      const field = document.getElementById("screening-metal-z");
      const status = document.getElementById("screening-metal-status");
      if (!field || !status) return;
      viewers.screening.metal = metal || "";
      viewers.screening.metalZ = atomicNumber || null;
      setMetalZ("screening", atomicNumber, metal);
      status.textContent = message || (metal ? "" : "Upload a valid XYZ file.");
    }

    function handleLocalXyzFile(prefix, file) {
      if (!file) return;
      const fileNameBox = document.getElementById(`${prefix}-file-name`);
      if (fileNameBox) fileNameBox.textContent = file.name;
      if (prefix === "screening") {
        setExternalMetal("", null, "Checking XYZ structure and metal center...");
        if (file.size > 2_000_000) {
          setExternalMetal("", null, "XYZ exceeds the 2 MB online verification limit.");
          showError("screening", "Uploaded XYZ exceeds the 2 MB supported text limit.");
          viewers.screening.text = "";
          return;
        }
      }
      const reader = new FileReader();
      reader.onload = async event => {
        const xyzText = String(event.target.result || "");
        render3DStructure(prefix, file.name, xyzText);
        if (prefix !== "screening") return;
        try {
          const response = await fetch("/api/structure/identify_metal", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({xyz_text: xyzText})
          });
          const data = await response.json();
          // Ignore a stale validation result if another file was opened meanwhile.
          if (viewers.screening.text !== xyzText) return;
          if (!response.ok || !data.ok) {
            setExternalMetal("", null, data.error || "Cannot identify metal from XYZ.");
            showError("screening", data.error || "Cannot identify metal from XYZ.");
            return;
          }
          clearError("screening");
          setExternalMetal(data.metal, data.metal_z);
        } catch (error) {
          if (viewers.screening.text === xyzText) {
            setExternalMetal("", null, "Metal validation request failed: " + error.message);
            showError("screening", "Metal validation failed: " + error.message);
          }
        }
      };
      reader.onerror = () => {
        if (prefix === "screening") setExternalMetal("", null, "Cannot read the selected XYZ file.");
      };
      reader.readAsText(file);
    }


    async function loadSingleStructure() {
      const button = document.getElementById("single-load-structure-btn");
      button.disabled = true;
      button.textContent = "Loading...";
      clearError("single");
      try {
        const payload = { structure_name: document.getElementById("single-structure-name").value };
        const res = await fetch("/api/structure", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
        const data = await res.json();
        if (!res.ok || !data.ok) { showError("single", data.error || "Structure loading failed."); return; }
        document.getElementById("single-meta").innerHTML = `<div><strong>Matched Structure:</strong> ${escapeHtml(data.matched_structure)}</div><div><strong>Matched XYZ file:</strong> ${escapeHtml(data.xyz_filename || "")}</div><div><strong>Metal Center (XYZ):</strong> ${escapeHtml(data.metal || "")} (Metal_Z = ${escapeHtml(data.metal_z || "")})</div>`;
        document.getElementById("single-meta").style.display = "block";
        setMetalZ("single", data.metal_z, data.metal);
        render3DStructure("single", data.xyz_filename || "", data.xyz_text || "");
      } catch (err) {
        showError("single", "Request failed: " + err.message);
      } finally {
        button.disabled = false;
        button.textContent = "Load 3D Structure";
      }
    }
