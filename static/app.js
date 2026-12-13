const PRESETS = {
  multi:
    "Teh studnt went to skool yesterday. Please recieve the documnt form the office. We will definately review your recomendation.",
  domain:
    "Dr. Sharma deployed PyTorch and BERT on Kubernetes for biomedical NLP tasks. Ananya analyzed pharmacokinetics data in Bengaluru using SQL and JSON APIs.",
  realword:
    "Their going to loose the game if they do not check weather the principal is right. Please write the report form your office.",
  grammar:
    "The studnts has submitted a apple yesterday. She go to skool every morning and many error was found.",
  retain:
    "Xyzqwk remained unchangd during the qwertz test, while the algorithm procesed the inputs.",
};

const state = {
  data: null,
  selectedTokenId: null,
  decisions: {}, // token_id -> { word: string, choice: 'accepted' | 'rejected' | 'alternative' }
};

const el = {
  modeSelect: document.getElementById("modeSelect"),
  inputText: document.getElementById("inputText"),
  checkBtn: document.getElementById("checkBtn"),
  acceptAllBtn: document.getElementById("acceptAllBtn"),
  rejectAllBtn: document.getElementById("rejectAllBtn"),
  confirmTerminalBtn: document.getElementById("confirmTerminalBtn"),
  statusBadge: document.getElementById("statusBadge"),
  highlightedText: document.getElementById("highlightedText"),
  flaggedCount: document.getElementById("flaggedCount"),
  inspectorBody: document.getElementById("inspectorBody"),
  originalDisplay: document.getElementById("originalDisplay"),
  intermediateBox: document.getElementById("intermediateBox"),
  intermediateDisplay: document.getElementById("intermediateDisplay"),
  correctedDisplay: document.getElementById("correctedDisplay"),
  baselineBox: document.getElementById("baselineBox"),
  baselineDisplay: document.getElementById("baselineDisplay"),
  grammarPanel: document.getElementById("grammarPanel"),
  grammarList: document.getElementById("grammarList"),
};

document.querySelectorAll(".btn-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.preset;
    el.inputText.value = PRESETS[key] || "";
    if (key === "grammar") {
      el.modeSelect.value = "strategy_1";
    }
  });
});

el.checkBtn.addEventListener("click", runCheck);
el.acceptAllBtn.addEventListener("click", () => applyBulkDecision("accept"));
el.rejectAllBtn.addEventListener("click", () => applyBulkDecision("reject"));
el.confirmTerminalBtn.addEventListener("click", confirmToTerminal);

async function runCheck() {
  const text = el.inputText.value;
  if (!text.trim()) {
    el.statusBadge.textContent = "Please enter text first";
    return;
  }

  el.statusBadge.textContent = "Analyzing...";
  el.checkBtn.disabled = true;

  try {
    const resp = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode: el.modeSelect.value }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      el.statusBadge.textContent = data.error || "Error";
      return;
    }

    state.data = data;
    state.decisions = {};
    state.selectedTokenId = null;

    // Initialize default recommendations for error tokens
    for (const item of data.flagged) {
      if (item.status === "non_word_error" || item.status === "real_word_error") {
        state.decisions[item.token_id] = { word: item.recommended, choice: "accepted" };
      }
    }

    if (data.flagged.length > 0) {
      state.selectedTokenId = data.flagged[0].token_id;
    }

    el.acceptAllBtn.disabled = data.errors.length === 0;
    el.rejectAllBtn.disabled = data.errors.length === 0;
    el.confirmTerminalBtn.disabled = false;
    el.statusBadge.textContent = `${data.errors.length} spelling error(s), ${data.flagged.length} total flagged`;

    renderAll();
  } catch (err) {
    el.statusBadge.textContent = "Request failed";
    console.error(err);
  } finally {
    el.checkBtn.disabled = false;
  }
}

function applyBulkDecision(type) {
  if (!state.data) return;
  for (const item of state.data.flagged) {
    if (item.status === "non_word_error" || item.status === "real_word_error") {
      if (type === "accept") {
        state.decisions[item.token_id] = { word: item.recommended, choice: "accepted" };
      } else {
        state.decisions[item.token_id] = { word: item.original, choice: "rejected" };
      }
    }
  }
  renderAll();
}

function buildLiveCorrectedText() {
  if (!state.data) return "";
  if (state.data.mode !== "task_a") {
    return state.data.corrected_text;
  }
  return state.data.tokens
    .map((t) => {
      const dec = state.decisions[t.token_id];
      return dec ? dec.word : t.original;
    })
    .join("");
}

function renderAll() {
  const data = state.data;
  if (!data) return;

  el.originalDisplay.textContent = data.original_text;
  el.correctedDisplay.textContent = buildLiveCorrectedText();

  if (data.intermediate_text !== undefined) {
    el.intermediateBox.classList.remove("hidden");
    el.intermediateDisplay.textContent = data.intermediate_text;
  } else {
    el.intermediateBox.classList.add("hidden");
  }

  if (data.baseline_text) {
    el.baselineBox.classList.remove("hidden");
    el.baselineDisplay.textContent = data.baseline_text;
  } else {
    el.baselineBox.classList.add("hidden");
  }

  el.flaggedCount.textContent = `${data.flagged.length} flagged`;
  renderHighlightedTokens();
  renderInspector();
  renderGrammarIssues();
}

function renderHighlightedTokens() {
  const data = state.data;
  el.highlightedText.innerHTML = "";
  el.highlightedText.classList.remove("empty-state");

  const flaggedIds = new Set(data.flagged.map((f) => f.token_id));

  for (const tok of data.tokens) {
    if (!flaggedIds.has(tok.token_id)) {
      el.highlightedText.appendChild(document.createTextNode(tok.original));
      continue;
    }

    const span = document.createElement("span");
    const dec = state.decisions[tok.token_id];
    let cls = `tok-pill tok-${tok.status}`;
    if (dec && dec.choice === "accepted") {
      cls += " tok-decided-accepted";
    } else if (dec && dec.choice === "alternative") {
      cls += " tok-decided-accepted";
    } else if (dec && dec.choice === "rejected") {
      cls += " tok-decided-rejected";
    }
    if (state.selectedTokenId === tok.token_id) {
      cls += " tok-selected";
    }

    span.className = cls;
    span.textContent = dec ? dec.word : tok.original;
    span.title = `${tok.original} -> ${dec ? dec.word : tok.recommended}`;
    span.addEventListener("click", () => {
      state.selectedTokenId = tok.token_id;
      renderHighlightedTokens();
      renderInspector();
    });
    el.highlightedText.appendChild(span);
  }
}

function renderInspector() {
  const data = state.data;
  const item = data.flagged.find((f) => f.token_id === state.selectedTokenId);
  if (!item) {
    el.inspectorBody.className = "inspector-body empty-state";
    el.inspectorBody.textContent = "No flagged token selected (or no errors detected in text).";
    return;
  }

  el.inspectorBody.className = "inspector-body";
  const dec = state.decisions[item.token_id];
  const activeWord = dec ? dec.word : item.recommended;

  let actionsHtml = "";
  if (item.candidates && item.candidates.length > 0) {
    actionsHtml = `
      <div class="decision-actions">
        <button type="button" class="btn-accept" id="btnAcceptTok">Accept "${escapeHtml(item.recommended)}"</button>
        <button type="button" class="btn-reject" id="btnRejectTok">Reject (Keep "${escapeHtml(item.original)}")</button>
      </div>
    `;
  }

  let tableHtml = "<p class='hint'>Original token retained — no replacement candidates applied.</p>";
  if (item.candidates && item.candidates.length > 0) {
    const rows = item.candidates
      .map((c) => {
        const isActive = activeWord === c.word && (!dec || dec.choice !== "rejected");
        return `
          <tr>
            <td><strong>${escapeHtml(c.word)}</strong></td>
            <td><strong>${c.total_score.toFixed(3)}</strong></td>
            <td>${c.lexical_score.toFixed(2)}</td>
            <td>${c.phonetic_score.toFixed(2)}</td>
            <td>${c.context_score.toFixed(2)}</td>
            <td>d=${c.edit_distance}</td>
            <td>
              <button type="button" class="btn-choose ${isActive ? "active" : ""}" data-word="${escapeHtml(c.word)}">
                ${isActive ? "Selected" : "Select"}
              </button>
            </td>
          </tr>
        `;
      })
      .join("");

    tableHtml = `
      <table class="cand-table">
        <thead>
          <tr>
            <th>Candidate</th>
            <th>Score</th>
            <th>Lex</th>
            <th>Phon</th>
            <th>Ctx</th>
            <th>Edit</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  el.inspectorBody.innerHTML = `
    <div class="inspector-header">
      <div>
        <strong>Original:</strong> "${escapeHtml(item.original)}"
        &rarr; <strong>Active:</strong> "${escapeHtml(activeWord)}"
      </div>
      <span class="badge badge-${item.status}">${item.status.replace(/_/g, " ")}</span>
    </div>
    <div class="explanation-box">${escapeHtml(item.explanation)}</div>
    ${actionsHtml}
    ${tableHtml}
  `;

  const btnAcc = document.getElementById("btnAcceptTok");
  const btnRej = document.getElementById("btnRejectTok");
  if (btnAcc) {
    btnAcc.addEventListener("click", () => {
      state.decisions[item.token_id] = { word: item.recommended, choice: "accepted" };
      renderAll();
    });
  }
  if (btnRej) {
    btnRej.addEventListener("click", () => {
      state.decisions[item.token_id] = { word: item.original, choice: "rejected" };
      renderAll();
    });
  }
  el.inspectorBody.querySelectorAll(".btn-choose").forEach((btn) => {
    btn.addEventListener("click", () => {
      const chosen = btn.dataset.word;
      state.decisions[item.token_id] = {
        word: chosen,
        choice: chosen === item.recommended ? "accepted" : "alternative",
      };
      renderAll();
    });
  });
}

function renderGrammarIssues() {
  const issues = state.data.grammar_issues || [];
  if (issues.length === 0) {
    el.grammarPanel.classList.add("hidden");
    el.grammarList.innerHTML = "";
    return;
  }
  el.grammarPanel.classList.remove("hidden");
  el.grammarList.innerHTML = issues
    .map(
      (g) =>
        `<li><strong>[${escapeHtml(g.category)}]</strong> "${escapeHtml(g.original)}" &rarr; "${escapeHtml(g.replacement || "(delete)")}": ${escapeHtml(g.explanation)}</li>`
    )
    .join("");
}

async function confirmToTerminal() {
  if (!state.data) return;
  const decisionsPayload = {};
  const actionLog = [];

  for (const item of state.data.flagged) {
    const dec = state.decisions[item.token_id];
    if (dec) {
      decisionsPayload[String(item.token_id)] = dec.word;
      actionLog.push(`'${item.original}' -> '${dec.word}' [${dec.choice}]`);
    }
  }

  const resp = await fetch("/api/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      original_text: state.data.original_text,
      decisions: decisionsPayload,
      action_log: actionLog,
      mode: state.data.mode,
      final_text: state.data.mode === "task_a" ? null : state.data.corrected_text,
    }),
  });
  if (resp.ok) {
    const out = await resp.json();
    el.correctedDisplay.textContent = out.corrected_text;
    el.statusBadge.textContent = "Logged original & corrected text to terminal!";
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
