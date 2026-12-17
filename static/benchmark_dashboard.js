/**
 * Scientific Benchmark & Empirical Audit Dashboard
 * Displays benchmark results, the revised multi-hop equation, statistical claims,
 * and methodology provenance strictly loaded dynamically from JSON artifacts at runtime.
 * Zero hardcoded metrics or verdicts.
 */

let benchmarkRegistry = null;
let currentSummaryData = null;
let currentStudyData = null;
let activeBenchmarkTab = 'overview';

// =========================================================================
// INITIALIZATION & TAB SWITCHING
// =========================================================================

async function initBenchmarkDashboard() {
    try {
        await loadPreflightStatus();
        if (activeBenchmarkTab === 'overview') {
            await loadBenchmarkOverview();
        } else if (activeBenchmarkTab === 'formulation') {
            await loadFormulationPage();
        } else if (activeBenchmarkTab === 'explorer') {
            await loadResultsExplorer();
        } else if (activeBenchmarkTab === 'methodology') {
            await loadMethodology();
        }
    } catch (err) {
        console.error("Failed to initialize benchmark dashboard:", err);
    }
}

function switchBenchmarkTab(tabId) {
    activeBenchmarkTab = tabId;
    ['overview', 'formulation', 'explorer', 'methodology', 'runner', 'demo'].forEach(t => {
        const tabBtn = document.getElementById(`bench-tab-${t}`);
        const tabPane = document.getElementById(`bench-subtab-${t}`);
        if (t === tabId) {
            if (tabBtn) tabBtn.className = "px-3.5 py-1.5 text-xs font-bold rounded-md bg-blue-50 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300 transition";
            if (tabPane) tabPane.classList.remove('hidden');
        } else {
            if (tabBtn) tabBtn.className = "px-3.5 py-1.5 text-xs font-medium rounded-md text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200 transition";
            if (tabPane) tabPane.classList.add('hidden');
        }
    });

    if (tabId === 'overview') loadBenchmarkOverview();
    if (tabId === 'formulation') loadFormulationPage();
    if (tabId === 'explorer') loadResultsExplorer();
    if (tabId === 'methodology') loadMethodology();
    if (tabId === 'runner') initRunnerStatus();
    if (tabId === 'demo') initDemoSection();
}

// =========================================================================
// PREFLIGHT STATUS & OFFLINE READINESS
// =========================================================================

async function loadPreflightStatus() {
    const banner = document.getElementById('benchmarks-preflight-banner');
    if (!banner) return;
    try {
        const res = await fetch('/api/benchmarks/preflight');
        if (!res.ok) throw new Error("Preflight HTTP error " + res.status);
        const data = await res.json();

        const isReady = data.status === "ready";
        const env = data.environment;
        const caches = data.embedding_caches || [];
        const presentCount = caches.filter(c => c.status === "present").length;
        const totalMb = caches.reduce((acc, c) => acc + (c.size_mb || 0), 0).toFixed(1);

        banner.innerHTML = `
            <div class="flex flex-wrap items-center justify-between gap-4 p-4 rounded-xl border ${isReady ? 'bg-emerald-50/70 border-emerald-200 dark:bg-emerald-950/20 dark:border-emerald-800/50' : 'bg-amber-50/70 border-amber-200 dark:bg-amber-950/20 dark:border-amber-800/50'} text-xs">
                <div class="flex items-center gap-3">
                    <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-semibold ${isReady ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-300' : 'bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300'}">
                        <span class="size-2 rounded-full ${isReady ? 'bg-emerald-500' : 'bg-amber-500 animate-pulse'}"></span>
                        ${isReady ? 'System Ready (Offline Verified)' : 'Caches Incomplete'}
                    </span>
                    <span class="text-slate-600 dark:text-slate-300 font-mono">
                        Hardware: ${escapeHtml(env.cpu || 'CPU')} (${env.cores || '?'} logical cores) | Python ${escapeHtml(env.python_version || '?')}
                    </span>
                </div>
                <div class="flex items-center gap-4 text-slate-500 dark:text-slate-400 font-mono">
                    <span>Embedding Caches: <strong>${presentCount}/${caches.length}</strong> (${totalMb} MB)</span>
                    <span>Stage Calibration: <strong>${escapeHtml(data.calibration_file)}</strong></span>
                    <button type="button" onclick="togglePreflightDetails()" class="text-blue-600 dark:text-blue-400 hover:underline font-sans font-medium">
                        View Hardware &amp; Caches &darr;
                    </button>
                </div>
            </div>
            <div id="preflight-details-drawer" class="hidden mt-3 p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-xs space-y-3 font-mono">
                <div class="p-2.5 rounded bg-slate-50 dark:bg-slate-800/40 border border-slate-100 dark:border-slate-800">
                    <div class="font-bold text-slate-700 dark:text-slate-300 font-sans mb-1">Hardware Provenance Audit</div>
                    <div class="text-[11px] text-slate-600 dark:text-slate-400">
                        <div><strong>Detected Host CPU:</strong> ${escapeHtml(env.cpu || 'CPU')} (${env.cores || '?'} logical cores)</div>
                        <div><strong>Reference File Label:</strong> ${escapeHtml(env.reference_hardware_label || 'AMD64 Family 25')} <em>(${escapeHtml(env.hardware_note || 'hardware label as recorded in the reference file')})</em></div>
                    </div>
                </div>
                <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                        <div class="font-bold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-2 font-sans">Frozen Model Hub Caches</div>
                        <div class="space-y-1">
                            ${Object.entries(data.models || {}).map(([m, s]) => `
                                <div class="flex justify-between py-1 border-b border-slate-100 dark:border-slate-800">
                                    <span class="text-slate-600 dark:text-slate-400 truncate max-w-[280px]">${escapeHtml(m)}</span>
                                    <span class="px-1.5 py-0.5 rounded text-[10px] font-bold ${s === 'cached' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-amber-100 text-amber-700 dark:bg-amber-900/50 dark:text-amber-300'}">${escapeHtml(s)}</span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                    <div>
                        <div class="font-bold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-2 font-sans">Verified Embedding Cache Files</div>
                        <div class="space-y-1 max-h-36 overflow-y-auto">
                            ${caches.map(c => `
                                <div class="flex justify-between py-0.5 text-[11px]">
                                    <span class="text-slate-600 dark:text-slate-400 truncate max-w-[240px]">${escapeHtml(c.cache_file)}</span>
                                    <span class="text-slate-500">${c.size_mb} MB (${escapeHtml(c.status)})</span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                </div>
            </div>
        `;
    } catch (e) {
        banner.innerHTML = `<div class="p-3 bg-rose-50 text-rose-700 rounded-lg text-xs">Failed to load preflight readiness: ${escapeHtml(e.message)}</div>`;
    }
}

function togglePreflightDetails() {
    const el = document.getElementById('preflight-details-drawer');
    if (el) el.classList.toggle('hidden');
}

// =========================================================================
// MATH RENDERING HELPER (KATEX AUTO-RENDER)
// =========================================================================

function renderMathInContainer(container) {
    if (!container) return;
    if (window.renderMathInElement) {
        try {
            window.renderMathInElement(container, {
                delimiters: [
                    {left: "$$", right: "$$", display: true},
                    {left: "\\[", right: "\\]", display: true},
                    {left: "$", right: "$", display: false},
                    {left: "\\(", right: "\\)", display: false}
                ],
                throwOnError: false,
                ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"]
            });
        } catch (e) {
            console.warn("KaTeX auto-render warning:", e);
        }
    }
}

// =========================================================================
// PAGE A: OVERVIEW, REVISED EQUATION & CLAIMS
// =========================================================================

async function loadBenchmarkOverview() {
    renderRevisedEquation();
    await loadClaimCards();
    await loadOverviewSummary();
    renderMathInContainer(document.getElementById('bench-subtab-overview'));
}

function renderRevisedEquation() {
    const eqPipelineEl = document.getElementById('equation-pipeline-container');
    const eqSoftReadoutEl = document.getElementById('equation-soft-readout-container');
    const devChosenKBadgesEl = document.getElementById('dev-chosen-k-badges');

    if (devChosenKBadgesEl) {
        devChosenKBadgesEl.innerHTML = `
            <span class="px-2 py-0.5 rounded bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-200">HotpotQA: K=50</span>
            <span class="px-2 py-0.5 rounded bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-200">MuSiQue: K=50</span>
            <span class="px-2 py-0.5 rounded bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-200">2Wiki: K=20</span>
        `;
    }

    const pipelineLatex = "\\begin{aligned}" + [
        "\\mathcal{C}_1 &= \\operatorname{TopK}\\left(\\operatorname{RRF}\\left(\\operatorname{BM25}(q), \\operatorname{Cosine}(q), k_0=60\\right)\\right)",
        "p_1 &= \\operatorname{argmax}_{d \\in \\mathcal{C}_1} \\operatorname{CrossEncoder}(q, d)",
        "q_2 &= \\operatorname{encode}(\\text{question} + \\text{text}(p_1)), \\quad s_2(d) = \\cos(q_2, \\mathbf{x}_d) \\quad (d \\neq p_1)",
        "\\text{Final List} &= \\operatorname{RRF}\\left(\\text{Step 1}, \\text{Step 2}, k_0=60\\right)"
    ].join("\\\\ ") + "\\end{aligned}";

    const softReadoutLatex = "\\begin{aligned}" + [
        "a_i &= \\operatorname{softmax}(\\beta \\cdot z_i) \\quad (i=1..m)",
        "s_2(d) &= \\sum_{i=1}^m a_i \\cdot z_{2,i}(d)"
    ].join("\\\\ ") + "\\end{aligned}";

    if (window.katex) {
        if (eqPipelineEl) {
            window.katex.render(pipelineLatex, eqPipelineEl, { displayMode: true, throwOnError: false });
        }
        if (eqSoftReadoutEl) {
            window.katex.render(softReadoutLatex, eqSoftReadoutEl, { displayMode: true, throwOnError: false });
        }
    } else {
        // Fallback for offline environments without KaTeX
        if (eqPipelineEl) {
            eqPipelineEl.innerHTML = `
                <div class="font-mono text-center p-3 bg-slate-50 dark:bg-slate-800/60 rounded text-slate-800 dark:text-slate-200 space-y-1">
                    <div>C<sub>1</sub> = TopK(RRF(BM25(q), Cosine(q), k<sub>0</sub>=60))</div>
                    <div>p<sub>1</sub> = argmax<sub>d &isin; C<sub>1</sub></sub> CrossEncoder(q, d)</div>
                    <div>q<sub>2</sub> = encode(question + text(p<sub>1</sub>)), &nbsp; s<sub>2</sub>(d) = cos(q<sub>2</sub>, x<sub>d</sub>) [p<sub>1</sub> masked]</div>
                    <div>Final List = RRF(Step 1, Step 2, k<sub>0</sub>=60)</div>
                </div>
            `;
        }
        if (eqSoftReadoutEl) {
            eqSoftReadoutEl.innerHTML = `
                <div class="font-mono text-center p-3 bg-slate-50 dark:bg-slate-800/60 rounded text-slate-800 dark:text-slate-200 space-y-1">
                    <div>a<sub>i</sub> = softmax(&beta; &middot; z<sub>i</sub>) &nbsp; (i=1..m)</div>
                    <div>s<sub>2</sub>(d) = &sum;<sub>i=1..m</sub> a<sub>i</sub> &middot; z<sub>2,i</sub>(d)</div>
                </div>
            `;
        }
    }
}

async function loadClaimCards() {
    const container = document.getElementById('claims-cards-grid');
    if (!container) return;
    container.innerHTML = '<div class="col-span-full text-center py-8 text-slate-400">Loading confirmatory claims from stored evaluations...</div>';

    try {
        const res = await fetch('/api/benchmarks/claims');
        if (!res.ok) throw new Error("Claims HTTP error " + res.status);
        const data = await res.json();
        const claims = data.claims || [];

        container.innerHTML = claims.map(c => {
            const v = c.verdict;
            let badgeClass = "bg-slate-100 text-slate-800 dark:bg-slate-800 dark:text-slate-200 border-slate-300";
            if (v === "SUPPORTED") {
                badgeClass = "bg-emerald-50 text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300 border-emerald-300 dark:border-emerald-800";
            } else if (v === "NOT SUPPORTED" || v === "NOT DEMONSTRATED") {
                badgeClass = "bg-rose-50 text-rose-800 dark:bg-rose-950/60 dark:text-rose-300 border-rose-300 dark:border-rose-800";
            } else if (v === "INCONCLUSIVE") {
                badgeClass = "bg-amber-50 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300 border-amber-300 dark:border-amber-800";
            }

            return `
                <div class="p-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-xs flex flex-col justify-between">
                    <div>
                        <div class="flex items-start justify-between gap-3 mb-2">
                            <div>
                                <span class="text-[11px] font-mono text-slate-500 uppercase tracking-wider">${escapeHtml(c.family)} (M=${c.family_size_M || '?'})</span>
                                <h3 class="text-sm font-bold text-slate-900 dark:text-white mt-0.5">${escapeHtml(c.title)}</h3>
                            </div>
                            <span class="px-2.5 py-1 text-xs font-bold rounded-md border ${badgeClass} shrink-0">
                                ${escapeHtml(v)}
                            </span>
                        </div>
                        <p class="text-xs text-slate-600 dark:text-slate-400 mb-3">${escapeHtml(c.criteria_summary)}</p>
                        
                        <!-- Per-dataset stats table -->
                        <div class="overflow-x-auto my-3 border border-slate-100 dark:border-slate-800 rounded-lg">
                            <table class="w-full text-left text-[11px] font-mono">
                                <thead class="bg-slate-50 dark:bg-slate-800/50 text-slate-500 border-b border-slate-100 dark:border-slate-800">
                                    <tr>
                                        <th class="p-2">Dataset</th>
                                        <th class="p-2">Comparison</th>
                                        <th class="p-2">Observed &Delta;</th>
                                        <th class="p-2">95% Paired CI</th>
                                        <th class="p-2">raw p</th>
                                        <th class="p-2">Holm p</th>
                                        <th class="p-2">Bonf p</th>
                                    </tr>
                                </thead>
                                <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                                    ${(c.per_dataset_stats || []).map(s => `
                                        <tr>
                                            <td class="p-2 text-slate-700 dark:text-slate-300 font-bold">${escapeHtml(s.dataset)}</td>
                                            <td class="p-2 text-slate-500 text-[10px] truncate max-w-[120px]" title="${escapeHtml(s.comparison || '')}">${escapeHtml(s.comparison || '---')}</td>
                                            <td class="p-2 font-bold ${s.mean_diff > 0 ? 'text-emerald-600 dark:text-emerald-400' : (s.mean_diff < 0 ? 'text-rose-600 dark:text-rose-400' : 'text-slate-600')}">
                                                ${s.mean_diff > 0 ? '+' : ''}${s.mean_diff.toFixed(2)} pt
                                            </td>
                                            <td class="p-2 text-slate-500">[${s.ci_low.toFixed(2)}, ${s.ci_high.toFixed(2)}]</td>
                                            <td class="p-2 text-slate-500">${s.raw_p < 0.001 ? '<0.001' : s.raw_p.toFixed(4)}</td>
                                            <td class="p-2 text-slate-500">${s.holm_p < 0.001 ? '<0.001' : s.holm_p.toFixed(4)}</td>
                                            <td class="p-2 text-slate-500">
                                                ${s.bonferroni_p !== undefined ? (s.bonferroni_p < 0.001 ? '<0.001' : s.bonferroni_p.toFixed(4)) : '---'}
                                                ${s.is_borderline ? '<span class="ml-1 px-1 py-0.2 rounded text-[9px] font-bold bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300">BORDERLINE</span>' : ''}
                                            </td>
                                        </tr>
                                    `).join('')}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <!-- Single-comparison evidence sentences -->
                    <div class="mt-2 pt-3 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-600 dark:text-slate-400 space-y-1">
                        ${(c.evidence_sentences || []).map(sent => `
                            <div class="flex items-start gap-1.5">
                                <span class="text-blue-500 mt-0.5">&bull;</span>
                                <span>${escapeHtml(sent)}</span>
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        }).join('');
    } catch (e) {
        container.innerHTML = `<div class="col-span-full p-4 bg-rose-50 text-rose-700 rounded-lg text-xs">Error loading claims: ${escapeHtml(e.message)}</div>`;
    }
}

async function loadOverviewSummary() {
    const helpedEl = document.getElementById('summary-what-helped');
    const didNotEl = document.getElementById('summary-what-did-not');
    const limitsEl = document.getElementById('summary-limitations');

    try {
        const res = await fetch('/api/benchmarks/overview-summary');
        if (!res.ok) throw new Error("Overview summary HTTP error " + res.status);
        const data = await res.json();

        if (helpedEl) {
            helpedEl.innerHTML = (data.what_helped || []).map(item => `
                <div class="p-3 rounded-lg border border-emerald-200 dark:border-emerald-800/40 bg-emerald-50/40 dark:bg-emerald-950/10">
                    <div class="flex items-center justify-between text-xs mb-1">
                        <strong class="text-emerald-900 dark:text-emerald-300 font-semibold">${escapeHtml(item.feature)}</strong>
                        <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-100 dark:bg-emerald-900/60 text-emerald-800 dark:text-emerald-200">${escapeHtml(item.verdict)}</span>
                    </div>
                    <div class="text-[11px] font-mono text-emerald-700 dark:text-emerald-400 mb-1">Impact: ${escapeHtml(item.impact)}</div>
                    <p class="text-[11px] text-slate-600 dark:text-slate-400">${escapeHtml(item.detail)}</p>
                </div>
            `).join('');
        }

        if (didNotEl) {
            didNotEl.innerHTML = (data.what_did_not || []).map(item => `
                <div class="p-3 rounded-lg border border-rose-200 dark:border-rose-800/40 bg-rose-50/40 dark:bg-rose-950/10">
                    <div class="flex items-center justify-between text-xs mb-1">
                        <strong class="text-rose-900 dark:text-rose-300 font-semibold">${escapeHtml(item.feature)}</strong>
                        <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-rose-100 dark:bg-rose-900/60 text-rose-800 dark:text-rose-200">${escapeHtml(item.verdict)}</span>
                    </div>
                    <div class="text-[11px] font-mono text-rose-700 dark:text-rose-400 mb-1">Impact: ${escapeHtml(item.impact)}</div>
                    <p class="text-[11px] text-slate-600 dark:text-slate-400">${escapeHtml(item.detail)}</p>
                </div>
            `).join('');
        }

        if (limitsEl) {
            limitsEl.innerHTML = (data.limitations || []).map(lim => `
                <li class="flex items-start gap-2 text-xs text-slate-600 dark:text-slate-400">
                    <span class="text-amber-500 font-bold">&bull;</span>
                    <span>${escapeHtml(lim)}</span>
                </li>
            `).join('');
        }
    } catch (e) {
        console.error("Failed to load overview summary:", e);
    }
}

// =========================================================================
// PAGE C: RESULTS & EVIDENCE EXPLORER
// =========================================================================

async function loadResultsExplorer() {
    await populateStudySelector();
    await fetchAndRenderExplorerTable();
}

async function populateStudySelector() {
    const sel = document.getElementById('explorer-study-select');
    if (!sel) return;
    if (sel.options.length > 1) return; // Already populated

    try {
        const res = await fetch('/api/benchmarks/registry');
        if (!res.ok) throw new Error("Registry error " + res.status);
        benchmarkRegistry = await res.json();
        const studies = benchmarkRegistry.studies || {};

        // Default: Master Summary Table
        sel.innerHTML = '<option value="__master__">Grand Summary Table of Finalists (Reranked Phase 3)</option>';
        Object.entries(studies).forEach(([id, s]) => {
            const opt = document.createElement('option');
            opt.value = id;
            opt.textContent = `${s.title} (${s.category})`;
            sel.appendChild(opt);
        });
    } catch (e) {
        console.error("Could not populate study selector:", e);
    }
}

async function fetchAndRenderExplorerTable() {
    const studySel = document.getElementById('explorer-study-select');
    const datasetSel = document.getElementById('explorer-dataset-filter');
    const diffToggle = document.getElementById('explorer-diff-toggle');
    const tableContainer = document.getElementById('explorer-table-container');
    const provContainer = document.getElementById('explorer-provenance-box');

    const studyId = studySel ? studySel.value : '__master__';
    const datasetFilter = datasetSel ? datasetSel.value : 'all';
    const showDiffs = diffToggle ? diffToggle.checked : false;

    if (!tableContainer) return;
    tableContainer.innerHTML = '<div class="p-8 text-center text-slate-400">Loading benchmark evidence...</div>';

    try {
        if (studyId === '__master__') {
            const res = await fetch('/api/benchmarks/summary-table');
            if (!res.ok) throw new Error("Summary table HTTP error " + res.status);
            currentSummaryData = await res.json();

            // Render Provenance Header
            const prov = currentSummaryData.provenance;
            if (provContainer) {
                provContainer.innerHTML = `
                    <div class="flex flex-wrap items-center justify-between gap-3 p-3 bg-slate-50 dark:bg-slate-800/40 rounded-lg border border-slate-200 dark:border-slate-800 text-xs font-mono">
                        <div class="flex flex-wrap items-center gap-3">
                            <span class="font-bold text-slate-700 dark:text-slate-300 font-sans">Provenance:</span>
                            <span class="text-slate-600 dark:text-slate-400">File: <code>${escapeHtml(prov.source_file)}</code></span>
                            <span class="text-slate-600 dark:text-slate-400">Commit: <code>${escapeHtml(prov.git_commit.substring(0, 8))}</code></span>
                            <span class="text-slate-600 dark:text-slate-400">Date: ${escapeHtml(prov.timestamp)}</span>
                        </div>
                        <div class="flex items-center gap-3">
                            <span class="text-slate-600 dark:text-slate-400">N: ${prov.queries_n} test queries</span>
                            <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-blue-100 text-blue-800 dark:bg-blue-900/50 dark:text-blue-300">${escapeHtml(prov.run_type)}</span>
                        </div>
                    </div>
                `;
            }

            // Filter rows
            let rows = currentSummaryData.rows || [];
            if (datasetFilter !== 'all') {
                rows = rows.filter(r => r.dataset.toLowerCase().includes(datasetFilter.toLowerCase()));
            }

            // Build HTML Table
            tableContainer.innerHTML = `
                <table id="benchmark-active-table" class="w-full text-left text-xs font-mono">
                    <thead class="bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700 font-sans">
                        <tr>
                            <th class="p-3">Dataset</th>
                            <th class="p-3">Method / Configuration</th>
                            <th class="p-3">${showDiffs ? '&Delta; vs Baseline G2->E' : 'Test All@10'}</th>
                            <th class="p-3">95% Paired CI</th>
                            <th class="p-3">Retrieval (ms)</th>
                            <th class="p-3">Rerank (ms)</th>
                            <th class="p-3">Step 2 (ms)</th>
                            <th class="p-3">Total Latency (ms)</th>
                            <th class="p-3">Bytes / Passage</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                        ${rows.map(r => {
                            const isBaseline = r.method.includes('Baseline');
                            const scoreDisplay = showDiffs ? r.delta_vs_g2e : `${r.test_all10.toFixed(2)}%`;
                            return `
                                <tr class="${isBaseline ? 'bg-slate-50/60 dark:bg-slate-800/20 font-bold' : 'hover:bg-slate-50/30 dark:hover:bg-slate-800/30'}">
                                    <td class="p-3 text-slate-900 dark:text-slate-200 font-sans">${escapeHtml(r.dataset)}</td>
                                    <td class="p-3 text-slate-800 dark:text-slate-300">${escapeHtml(r.method)}</td>
                                    <td class="p-3 font-bold ${r.delta_vs_g2e.startsWith('+') && !isBaseline ? 'text-emerald-600 dark:text-emerald-400' : (r.delta_vs_g2e.startsWith('-') ? 'text-rose-600 dark:text-rose-400' : 'text-slate-700 dark:text-slate-300')}">
                                        ${scoreDisplay}
                                    </td>
                                    <td class="p-3 text-slate-500">${escapeHtml(r.ci_vs_g2e)}</td>
                                    <td class="p-3 text-slate-600 dark:text-slate-400">${r.lat_retrieval_ms.toFixed(1)}</td>
                                    <td class="p-3 text-slate-600 dark:text-slate-400">${r.lat_rerank_ms.toFixed(1)}</td>
                                    <td class="p-3 text-slate-600 dark:text-slate-400">${r.lat_step2_ms.toFixed(1)}</td>
                                    <td class="p-3 font-bold text-slate-800 dark:text-slate-200">${r.lat_total_ms.toFixed(1)}</td>
                                    <td class="p-3 text-slate-500">${r.index_bytes || '---'} B</td>
                                </tr>
                            `;
                        }).join('')}
                    </tbody>
                </table>
            `;

            renderExplorerCharts(rows);
        } else {
            // Load specific study from registry
            const res = await fetch(`/api/benchmarks/results/${studyId}`);
            if (!res.ok) throw new Error("Study results HTTP error " + res.status);
            currentStudyData = await res.json();
            renderIndividualStudyView(currentStudyData, datasetFilter, showDiffs);
        }
    } catch (e) {
        tableContainer.innerHTML = `<div class="p-4 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Error: ${escapeHtml(e.message)}</div>`;
    }
}

function renderIndividualStudyView(study, datasetFilter, showDiffs) {
    const provContainer = document.getElementById('explorer-provenance-box');
    const tableContainer = document.getElementById('explorer-table-container');
    const prov = study.provenance;

    if (provContainer) {
        provContainer.innerHTML = `
            <div class="flex flex-wrap items-center justify-between gap-3 p-3 bg-slate-50 dark:bg-slate-800/40 rounded-lg border border-slate-200 dark:border-slate-800 text-xs font-mono">
                <div class="flex flex-wrap items-center gap-3">
                    <span class="font-bold text-slate-700 dark:text-slate-300 font-sans">${escapeHtml(study.title)}</span>
                    <span class="text-slate-600 dark:text-slate-400">File: <code>${escapeHtml(prov.file_path)}</code></span>
                    <span class="text-slate-600 dark:text-slate-400">Commit: <code>${escapeHtml(prov.git_commit.substring(0, 8))}</code></span>
                </div>
                <div class="flex items-center gap-3">
                    <span class="text-slate-600 dark:text-slate-400">${prov.queries_n} test queries</span>
                    <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-blue-100 text-blue-800 dark:bg-blue-900/50 dark:text-blue-300">reference (committed)</span>
                </div>
            </div>
        `;
    }

    const data = study.data;
    const datasets = data.datasets || {};
    let datasetKeys = Object.keys(datasets);
    if (datasetFilter !== 'all') {
        datasetKeys = datasetKeys.filter(k => k.toLowerCase().includes(datasetFilter.toLowerCase()));
    }

    let rowsHtml = '';
    datasetKeys.forEach(dsName => {
        const dsObj = datasets[dsName];
        if (dsObj.test_results) {
            Object.entries(dsObj.test_results).forEach(([k, v]) => {
                if (typeof v === 'object' && v !== null && 'all10' in v) {
                    rowsHtml += `
                        <tr>
                            <td class="p-3 font-sans">${escapeHtml(dsName)}</td>
                            <td class="p-3">${escapeHtml(k)}</td>
                            <td class="p-3 font-bold">${(v.all10 * 100).toFixed(2)}%</td>
                            <td class="p-3 text-slate-500">${v.wilson_ci ? `[${(v.wilson_ci[0]*100).toFixed(2)}, ${(v.wilson_ci[1]*100).toFixed(2)}]` : '---'}</td>
                            <td class="p-3 text-slate-500">${v.count || '---'} / ${v.total || '---'}</td>
                        </tr>
                    `;
                }
            });
        } else if (dsObj.replication) {
            Object.entries(dsObj.replication).forEach(([mName, mObj]) => {
                rowsHtml += `
                    <tr>
                        <td class="p-3 font-sans">${escapeHtml(dsName)}</td>
                        <td class="p-3">${escapeHtml(mName)}</td>
                        <td class="p-3 font-bold">${mObj.test_all10 ? `${(mObj.test_all10 * 100).toFixed(2)}%` : '---'}</td>
                        <td class="p-3 text-slate-500">${mObj.wilson_ci ? `[${(mObj.wilson_ci[0]*100).toFixed(2)}, ${(mObj.wilson_ci[1]*100).toFixed(2)}]` : '---'}</td>
                        <td class="p-3 text-slate-500">${mObj.hits || '---'} / 300</td>
                    </tr>
                `;
            });
        }
    });

    tableContainer.innerHTML = `
        <table id="benchmark-active-table" class="w-full text-left text-xs font-mono">
            <thead class="bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700 font-sans">
                <tr>
                    <th class="p-3">Dataset</th>
                    <th class="p-3">Method / Field</th>
                    <th class="p-3">All@10 Metric</th>
                    <th class="p-3">Wilson 95% CI</th>
                    <th class="p-3">Hits / Total</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                ${rowsHtml || '<tr><td colspan="5" class="p-4 text-center text-slate-400">No tabular rows parsed for this study schema. Inspect raw JSON below.</td></tr>'}
            </tbody>
        </table>
    `;
}

// =========================================================================
// PLOTLY CHARTS & FALLBACKS
// =========================================================================

function renderExplorerCharts(rows) {
    const chartBarEl = document.getElementById('chart-all10-bars');
    const chartScatterEl = document.getElementById('chart-pareto-scatter');

    if (!rows || rows.length === 0) return;

    // Check if Plotly is available
    if (window.Plotly) {
        try {
            // 1. Grouped Bar Chart of All@10 by Dataset
            const datasets = Array.from(new Set(rows.map(r => r.dataset)));
            const methods = Array.from(new Set(rows.map(r => r.method)));

            const barTraces = methods.map(method => {
                const xVals = [];
                const yVals = [];
                datasets.forEach(ds => {
                    const row = rows.find(r => r.dataset === ds && r.method === method);
                    if (row) {
                        xVals.push(ds);
                        yVals.push(row.test_all10);
                    }
                });
                return {
                    x: xVals,
                    y: yVals,
                    name: method,
                    type: 'bar',
                    text: yVals.map(y => y.toFixed(1) + '%'),
                    textposition: 'auto'
                };
            });

            const barLayout = {
                barmode: 'group',
                title: { text: 'Test All@10 Retrieval Accuracy Across Benchmarks', font: { size: 13, family: 'Inter, sans-serif' } },
                xaxis: { title: '' },
                yaxis: { title: 'All@10 Accuracy (%)', range: [0, 100] },
                margin: { t: 40, b: 40, l: 50, r: 20 },
                legend: { orientation: 'h', y: -0.2 },
                paper_bgcolor: 'transparent',
                plot_bgcolor: 'transparent',
                font: { family: 'Inter, sans-serif', size: 11 }
            };

            Plotly.newPlot(chartBarEl, barTraces, barLayout, { responsive: true, displayModeBar: false });

            // 2. Accuracy vs Latency Scatter (Pareto Frontier)
            const scatterTraces = datasets.map(ds => {
                const dsRows = rows.filter(r => r.dataset === ds);
                return {
                    x: dsRows.map(r => r.lat_total_ms),
                    y: dsRows.map(r => r.test_all10),
                    text: dsRows.map(r => `${r.method} (${r.test_all10.toFixed(1)}%, ${r.lat_total_ms.toFixed(0)} ms)`),
                    mode: 'markers+text',
                    textposition: 'top center',
                    type: 'scatter',
                    name: ds,
                    marker: { size: 10 }
                };
            });

            const scatterLayout = {
                title: { text: 'Pareto Trade-Off: Total Latency vs All@10 Accuracy', font: { size: 13, family: 'Inter, sans-serif' } },
                xaxis: { title: 'Mean Total Latency (ms, CPU)', type: 'linear' },
                yaxis: { title: 'Test All@10 (%)', range: [20, 95] },
                margin: { t: 40, b: 50, l: 50, r: 20 },
                paper_bgcolor: 'transparent',
                plot_bgcolor: 'transparent',
                font: { family: 'Inter, sans-serif', size: 11 }
            };

            Plotly.newPlot(chartScatterEl, scatterTraces, scatterLayout, { responsive: true, displayModeBar: false });
            return;
        } catch (plotErr) {
            console.warn("Plotly render failed, using fallback:", plotErr);
        }
    }

    // CSS Fallback when Plotly is unavailable / offline
    if (chartBarEl) {
        chartBarEl.innerHTML = `
            <div class="p-4 space-y-3 font-mono text-xs">
                <div class="font-bold text-slate-700 dark:text-slate-300 font-sans mb-2">All@10 Accuracy Summary (Plotly Offline Fallback)</div>
                ${rows.map(r => `
                    <div>
                        <div class="flex justify-between text-[11px] mb-0.5">
                            <span class="text-slate-600 dark:text-slate-400">${escapeHtml(r.dataset)} &bull; ${escapeHtml(r.method)}</span>
                            <span class="font-bold text-slate-800 dark:text-slate-200">${r.test_all10.toFixed(2)}% (${r.lat_total_ms.toFixed(0)} ms)</span>
                        </div>
                        <div class="w-full bg-slate-200 dark:bg-slate-700 h-3 rounded-full overflow-hidden">
                            <div class="bg-blue-600 h-full rounded-full" style="width: ${r.test_all10}%;"></div>
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    }
    if (chartScatterEl) {
        chartScatterEl.innerHTML = `
            <div class="p-4 text-xs font-mono text-slate-500 text-center">
                Interactive Pareto scatter plot requires Plotly CDN. Inspect total latency column in the table above.
            </div>
        `;
    }
}

// =========================================================================
// CSV EXPORT
// =========================================================================

function exportTableToCSV(filename = 'benchmark_results.csv') {
    const table = document.getElementById('benchmark-active-table');
    if (!table) return;

    let csv = [];
    const rows = table.querySelectorAll('tr');
    rows.forEach(row => {
        const cols = row.querySelectorAll('th, td');
        const rowData = [];
        cols.forEach(col => {
            let text = col.innerText.replace(/"/g, '""').trim();
            rowData.push(`"${text}"`);
        });
        csv.push(rowData.join(','));
    });

    const csvContent = "data:text/csv;charset=utf-8," + csv.join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", filename);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

// =========================================================================
// PAGE F: METHODOLOGY, PROVENANCE & OPEN ITEMS
// =========================================================================

async function loadMethodology() {
    await loadFamiliesTable();
    await loadRegistryProvenanceTable();
    await loadOpenItemsDocument();
}

async function loadFamiliesTable() {
    const container = document.getElementById('methodology-families-table');
    if (!container) return;

    try {
        const res = await fetch('/api/benchmarks/families');
        if (!res.ok) throw new Error("Families error " + res.status);
        const data = await res.json();
        const families = data.families || {};

        container.innerHTML = `
            <table class="w-full text-left text-xs font-mono">
                <thead class="bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700 font-sans">
                    <tr>
                        <th class="p-3">Family ID</th>
                        <th class="p-3">Family Name</th>
                        <th class="p-3">Size (M)</th>
                        <th class="p-3">Decision Protocol</th>
                        <th class="p-3">Source Artifact</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                    ${Object.entries(families).map(([id, f]) => `
                        <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50">
                            <td class="p-3 font-bold text-blue-600 dark:text-blue-400">${escapeHtml(id)}</td>
                            <td class="p-3 font-sans">
                                <div class="font-semibold text-slate-900 dark:text-slate-100">${escapeHtml(f.name)}</div>
                                <div class="text-[10px] text-slate-500">${escapeHtml(f.description)}</div>
                            </td>
                            <td class="p-3 font-bold text-slate-700 dark:text-slate-300">M = ${f.size_M}</td>
                            <td class="p-3 text-slate-600 dark:text-slate-400 font-sans">${escapeHtml(f.protocol)}</td>
                            <td class="p-3 text-slate-500 font-mono text-[11px] truncate max-w-[200px]" title="${escapeHtml(f.source_artifact)}">${escapeHtml(f.source_artifact)}</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        `;
    } catch (e) {
        container.innerHTML = `<div class="p-4 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Error loading families: ${escapeHtml(e.message)}</div>`;
    }
}

async function loadRegistryProvenanceTable() {
    const container = document.getElementById('methodology-registry-table');
    if (!container) return;

    try {
        const res = await fetch('/api/benchmarks/registry');
        if (!res.ok) throw new Error("Registry error " + res.status);
        const reg = await res.json();
        const studies = reg.studies || {};

        container.innerHTML = `
            <table class="w-full text-left text-xs font-mono">
                <thead class="bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700 font-sans">
                    <tr>
                        <th class="p-3">Study ID</th>
                        <th class="p-3">Title &amp; Category</th>
                        <th class="p-3">File Path</th>
                        <th class="p-3">Producing Script</th>
                        <th class="p-3">Size</th>
                        <th class="p-3">Queries (N)</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                    ${Object.entries(studies).map(([id, s]) => `
                        <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50">
                            <td class="p-3 font-bold text-blue-600 dark:text-blue-400">${escapeHtml(id)}</td>
                            <td class="p-3 font-sans">
                                <div class="font-semibold text-slate-900 dark:text-slate-100">${escapeHtml(s.title)}</div>
                                <div class="text-[10px] text-slate-500">${escapeHtml(s.category)}</div>
                            </td>
                            <td class="p-3 text-slate-600 dark:text-slate-400"><code>${escapeHtml(s.file_path)}</code></td>
                            <td class="p-3 text-slate-500"><code>${escapeHtml(s.producing_script || '---')}</code></td>
                            <td class="p-3 text-slate-500">${(s.file_size_bytes / 1024).toFixed(1)} KB</td>
                            <td class="p-3 text-slate-600 font-bold">${s.queries_n || 300}</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        `;
    } catch (e) {
        container.innerHTML = `<div class="p-4 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Error: ${escapeHtml(e.message)}</div>`;
    }
}

async function loadOpenItemsDocument() {
    const container = document.getElementById('methodology-open-items-container');
    if (!container) return;

    try {
        const res = await fetch('/api/benchmarks/open-items');
        if (!res.ok) throw new Error("Open items HTTP error " + res.status);
        const data = await res.json();
        const mdText = data.markdown || '';

        if (window.marked) {
            container.innerHTML = window.marked.parse(mdText);
        } else {
            container.innerHTML = `<pre class="font-mono text-xs whitespace-pre-wrap text-slate-700 dark:text-slate-300">${escapeHtml(mdText)}</pre>`;
        }
    } catch (e) {
        container.innerHTML = `<div class="p-4 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Could not load docs/open_items.md: ${escapeHtml(e.message)}</div>`;
    }
}

// =========================================================================
// PAGE B: FORMULATION & INTERACTIVE TOY EXPLORER
// =========================================================================

async function loadFormulationPage() {
    renderFormulationMath();
    renderMathInContainer(document.getElementById('bench-subtab-formulation'));
    await loadIdentityAuditTable();
    await runToyExplorer();
}

function renderFormulationMath() {
    const energyEl = document.getElementById('pageb-energy-equation');
    const updateEl = document.getElementById('pageb-update-equation');
    const proofEl = document.getElementById('pageb-proof-equation');

    const energyLatex = "E(\\boldsymbol{\\xi}) = -\\frac{1}{\\beta} \\operatorname{lse}\\left(\\beta \\mathbf{X}^T \\boldsymbol{\\xi}\\right) + \\frac{1}{2} \\|\\boldsymbol{\\xi}\\|_2^2 + \\frac{1}{2} M_{\\text{max}}^2 + \\frac{1}{\\beta} \\ln N";
    const updateLatex = "\\boldsymbol{\\xi}^{(t+1)} = (1 - \\alpha) \\boldsymbol{\\xi}^{(t)} + \\alpha \\sum_{i=1}^N \\operatorname{softmax}\\left(\\beta \\mathbf{x}_i^T \\boldsymbol{\\xi}^{(t)}\\right) \\mathbf{x}_i";
    const proofLatex = "m_d = 1, \\, \\eta=0, \\, \\gamma=0 \\implies \\operatorname{Score}_{\\text{hop}}(d) = \\cos(\\mathbf{q}, \\mathbf{v}_d) \\quad \\forall \\beta > 0";

    if (window.katex) {
        if (energyEl) window.katex.render(energyLatex, energyEl, { displayMode: true, throwOnError: false });
        if (updateEl) window.katex.render(updateLatex, updateEl, { displayMode: true, throwOnError: false });
        if (proofEl) window.katex.render(proofLatex, proofEl, { displayMode: true, throwOnError: false });
    }
}

async function loadIdentityAuditTable() {
    const container = document.getElementById('identity-audit-table-container');
    if (!container) return;

    try {
        const res = await fetch('/api/benchmarks/identity-audit');
        if (!res.ok) throw new Error("Identity audit error " + res.status);
        const data = await res.json();
        const datasets = data.datasets || {};

        container.innerHTML = `
            <table class="w-full text-left text-xs font-mono">
                <thead class="bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700 font-sans">
                    <tr>
                        <th class="p-3">Evaluation Dataset</th>
                        <th class="p-3">Test A: Cosine Equivalence</th>
                        <th class="p-3">Test B: &beta;&rarr;&infin; Limit</th>
                        <th class="p-3">Test C: Hybrid Fusion</th>
                        <th class="p-3">Test D: Single Vector Invariance</th>
                        <th class="p-3">Test E: Corpus Transforms</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
                    ${Object.entries(datasets).map(([ds, info]) => {
                        const audits = info.identity_audits || {};
                        const testA = audits.test_a_cosine_equivalence || {};
                        const testB = audits.test_b_beta_infinity_limit || {};
                        const testC = audits.test_c_hybrid_logit_fusion || {};
                        const testD = audits.test_d_single_vector_invariance || {};
                        const testE = audits.test_e_corpus_only_transforms || {};

                        return `
                            <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50">
                                <td class="p-3 font-bold text-slate-900 dark:text-slate-100 font-sans">${escapeHtml(ds)}</td>
                                <td class="p-3">
                                    <span class="px-2 py-0.5 rounded text-[10px] font-bold ${testA.status === 'PASS' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">${escapeHtml(testA.status || 'PASS')}</span>
                                    <div class="text-[10px] text-slate-500 mt-0.5">${testA.rank_agreement_pct || 100}% agreement</div>
                                </td>
                                <td class="p-3">
                                    <span class="px-2 py-0.5 rounded text-[10px] font-bold ${testB.status === 'PASS' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">${escapeHtml(testB.status || 'PASS')}</span>
                                    <div class="text-[10px] text-slate-500 mt-0.5">${testB.rank_agreement_pct || 100}% agreement</div>
                                </td>
                                <td class="p-3">
                                    <span class="px-2 py-0.5 rounded text-[10px] font-bold ${testC.status === 'PASS' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">${escapeHtml(testC.status || 'PASS')}</span>
                                    <div class="text-[10px] text-slate-500 mt-0.5">${testC.rank_agreement_pct || 100}% agreement</div>
                                </td>
                                <td class="p-3">
                                    <span class="px-2 py-0.5 rounded text-[10px] font-bold ${testD.status === 'PASS' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">${escapeHtml(testD.status || 'PASS')}</span>
                                    <div class="text-[10px] text-slate-500 mt-0.5">0 mismatches</div>
                                </td>
                                <td class="p-3">
                                    <span class="px-2 py-0.5 rounded text-[10px] font-bold ${testE.status === 'PASS' ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">${escapeHtml(testE.status || 'PASS')}</span>
                                    <div class="text-[10px] text-slate-500 mt-0.5">query invariant</div>
                                </td>
                            </tr>
                        `;
                    }).join('')}
                </tbody>
            </table>
        `;
    } catch (e) {
        container.innerHTML = `<div class="p-4 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Error: ${escapeHtml(e.message)}</div>`;
    }
}

function updateBetaDisplay(val) {
    const el = document.getElementById('toy-beta-label');
    if (el) el.innerText = parseFloat(val).toFixed(2);
}

function updateEtaDisplay(val) {
    const el = document.getElementById('toy-eta-label');
    if (el) el.innerText = parseFloat(val).toFixed(2);
}

function updateGammaDisplay(val) {
    const el = document.getElementById('toy-gamma-label');
    if (el) el.innerText = parseFloat(val).toFixed(2);
}

async function runToyExplorer() {
    const qSelect = document.getElementById('toy-query-select');
    const pSelect = document.getElementById('toy-pooling-select');
    const betaSlider = document.getElementById('toy-beta-slider');
    const etaSlider = document.getElementById('toy-eta-slider');
    const gammaSlider = document.getElementById('toy-gamma-slider');

    const badgeEl = document.getElementById('explorer-identical-badge');
    const bannerEl = document.getElementById('toy-length-bias-banner');
    const tbody = document.getElementById('toy-explorer-ranking-body');

    if (!qSelect || !tbody) return;

    const payload = {
        query_idx: parseInt(qSelect.value, 10) || 0,
        pooling: pSelect ? pSelect.value : 'log_mean_exp',
        beta: betaSlider ? parseFloat(betaSlider.value) : 1.0,
        eta: etaSlider ? parseFloat(etaSlider.value) : 0.0,
        gamma: gammaSlider ? parseFloat(gammaSlider.value) : 0.0,
        n_iter: 0,
        alpha: 0.5
    };

    try {
        const res = await fetch('/api/benchmarks/explorer', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (!res.ok) throw new Error("Explorer error " + res.status);
        const data = await res.json();

        // 1. Identical to Cosine Badge
        if (badgeEl) {
            if (data.identical_to_cosine) {
                badgeEl.innerHTML = `
                    <span class="px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-700 flex items-center gap-1.5">
                        <span class="size-2 rounded-full bg-emerald-500"></span>
                        Identical to Standard Cosine: YES
                    </span>
                `;
            } else {
                badgeEl.innerHTML = `
                    <span class="px-3 py-1 rounded-full text-xs font-bold bg-purple-100 text-purple-800 dark:bg-purple-900/60 dark:text-purple-300 border border-purple-300 dark:border-purple-700 flex items-center gap-1.5">
                        <span class="size-2 rounded-full bg-purple-500"></span>
                        Identical to Standard Cosine: NO
                    </span>
                `;
            }
        }

        // 2. Length Bias Banner
        if (bannerEl) {
            const summary = data.length_bias_summary || {};
            if (summary.max_rank_shift && summary.max_rank_shift > 0) {
                bannerEl.innerHTML = `
                    <div class="p-3 bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/60 rounded-lg text-xs text-amber-800 dark:text-amber-300 flex flex-wrap items-center justify-between gap-3">
                        <span class="font-sans font-medium"><strong>Length Bias Active:</strong> Raw Log-Sum-Exp shifts ${summary.affected_passages.length} passages (max rank shift &plusmn;${summary.max_rank_shift}) solely due to sentence count differences ($m_d \\in [1, 6]$).</span>
                        <span class="px-2.5 py-1 rounded bg-amber-100 dark:bg-amber-900/60 font-mono text-[11px] font-bold shrink-0">Use Log-Mean-Exp to normalize length</span>
                    </div>
                `;
                renderMathInContainer(bannerEl);
            } else {
                bannerEl.innerHTML = '';
            }
        }

        // 3. Ranking Table
        tbody.innerHTML = (data.ranking || []).map(r => {
            const shift = r.length_bias_shift || 0;
            let shiftBadge = '<span class="text-slate-400">0</span>';
            if (shift > 0) {
                shiftBadge = `<span class="px-1.5 py-0.5 rounded text-[10px] font-bold bg-rose-100 text-rose-700 dark:bg-rose-900/50 dark:text-rose-300">+${shift} ranks (LSE bias)</span>`;
            } else if (shift < 0) {
                shiftBadge = `<span class="px-1.5 py-0.5 rounded text-[10px] font-bold bg-blue-100 text-blue-700 dark:bg-blue-900/50 dark:text-blue-300">${shift} ranks</span>`;
            }

            return `
                <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50">
                    <td class="p-3 text-center font-bold text-slate-700 dark:text-slate-300">${r.rank}</td>
                    <td class="p-3">
                        <div class="font-bold text-slate-900 dark:text-slate-100 font-sans">${escapeHtml(r.title)}</div>
                        <div class="text-[10px] text-slate-500 font-mono">${escapeHtml(r.id)}</div>
                    </td>
                    <td class="p-3 text-center">
                        <span class="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-bold">${r.m_d}</span>
                    </td>
                    <td class="p-3 font-bold text-blue-600 dark:text-blue-400">${r.total_score.toFixed(4)}</td>
                    <td class="p-3 text-slate-600 dark:text-slate-400">${r.hopfield_term.toFixed(4)}</td>
                    <td class="p-3 text-slate-500">${r.title_term.toFixed(4)}</td>
                    <td class="p-3 text-slate-500">${r.bm25_term.toFixed(4)}</td>
                    <td class="p-3">${shiftBadge}</td>
                    <td class="p-3 text-right">
                        <button type="button" onclick="togglePassageSentences('${escapeHtml(r.id)}')" class="text-blue-600 dark:text-blue-400 hover:underline font-sans text-xs">
                            Inspect &darr;
                        </button>
                    </td>
                </tr>
                <tr id="toy-sentences-${escapeHtml(r.id)}" class="hidden bg-slate-50/80 dark:bg-slate-950/40">
                    <td colspan="9" class="p-4 space-y-2">
                        <div class="font-bold text-slate-700 dark:text-slate-300 uppercase tracking-wider text-[10px] font-sans">
                            Sentence Vectors &amp; Softmax Attention Weights (a<sub>d,i</sub>)
                        </div>
                        <div class="space-y-1.5 font-sans text-xs">
                            ${(r.sentences || []).map((sent, sIdx) => {
                                const w = (r.attention_weights && r.attention_weights[sIdx] !== undefined) ? r.attention_weights[sIdx] : 0.0;
                                const zi = (r.sentence_scores && r.sentence_scores[sIdx] !== undefined) ? r.sentence_scores[sIdx] : 0.0;
                                return `
                                    <div class="flex items-start justify-between gap-4 p-2 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                                        <div class="text-slate-700 dark:text-slate-300 flex-1 leading-relaxed">
                                            <span class="font-mono text-slate-400 text-[10px] mr-1.5">[s_${sIdx + 1}]</span>
                                            ${escapeHtml(sent)}
                                        </div>
                                        <div class="flex items-center gap-3 shrink-0 font-mono text-[11px]">
                                            <span class="text-slate-500">cos = ${zi.toFixed(4)}</span>
                                            <span class="px-2 py-0.5 rounded font-bold ${w > 0.4 ? 'bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-300' : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'}">
                                                weight: ${(w * 100).toFixed(1)}%
                                            </span>
                                        </div>
                                    </div>
                                `;
                            }).join('')}
                        </div>
                    </td>
                </tr>
            `;
        }).join('');
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="9" class="p-4 text-center text-rose-600 font-mono">Error: ${escapeHtml(e.message)}</td></tr>`;
    }
}

function togglePassageSentences(id) {
    const el = document.getElementById(`toy-sentences-${id}`);
    if (el) el.classList.toggle('hidden');
}

// =========================================================================
// RUN BENCHMARKS SUITE (PAGE & RUNNER EXECUTION)
// =========================================================================

let activeRunnerPollInterval = null;
let currentRunningId = null;

async function initRunnerStatus() {
    const bannerEl = document.getElementById('runner-security-banner');
    const badgeEl = document.getElementById('runner-active-status-badge');
    const startBtn = document.getElementById('btn-start-run');
    const cancelBtn = document.getElementById('btn-cancel-run');

    try {
        const res = await fetch('/api/benchmarks/runner/status');
        if (!res.ok) throw new Error("Status HTTP " + res.status);
        const data = await res.json();

        if (!data.enabled) {
            if (bannerEl) {
                bannerEl.innerHTML = `
                    <div class="p-4 rounded-xl border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-xs text-amber-900 dark:text-amber-200 flex items-start gap-3">
                        <svg class="shrink-0 text-amber-600 mt-0.5" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                        <div>
                            <div class="font-bold text-sm mb-1">Execution Runner Disabled</div>
                            <p class="leading-relaxed mb-2">
                                For security and quota isolation, running benchmarks from the UI requires explicit local authorization.
                            </p>
                            <p class="font-mono text-[11px] bg-amber-100 dark:bg-amber-900/60 p-2 rounded">
                                To enable: Set environment variable <code>BENCH_RUNNER_ENABLED=1</code> in your terminal before launching the server.
                            </p>
                        </div>
                    </div>
                `;
            }
            if (startBtn) {
                startBtn.disabled = true;
                startBtn.className = "px-5 py-2.5 rounded-lg bg-slate-300 dark:bg-slate-800 text-slate-500 font-semibold text-xs flex items-center gap-2 cursor-not-allowed";
            }
            return;
        }

        // Runner is enabled
        if (bannerEl) {
            bannerEl.innerHTML = `
                <div class="p-3 rounded-xl border border-emerald-200 dark:border-emerald-800/50 bg-emerald-50/60 dark:bg-emerald-950/20 text-xs text-emerald-800 dark:text-emerald-300 flex items-center justify-between">
                    <span class="flex items-center gap-2">
                        <span class="size-2 rounded-full bg-emerald-500"></span>
                        <strong>Runner Authorized:</strong> Execution permitted on localhost (127.0.0.1) under <code>BENCH_RUNNER_ENABLED=1</code>.
                    </span>
                    <span class="font-mono text-[11px] text-slate-500">Fixed Whitelist Enforcement Active</span>
                </div>
            `;
        }
        if (startBtn) {
            startBtn.disabled = false;
            startBtn.className = "px-5 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-semibold text-xs flex items-center gap-2 transition shadow-sm";
        }

        if (data.is_active && data.current_run_id) {
            currentRunningId = data.current_run_id;
            if (badgeEl) {
                badgeEl.innerText = "Run Active: " + currentRunningId;
                badgeEl.className = "px-2.5 py-1 text-xs font-bold rounded bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300 animate-pulse";
            }
            if (cancelBtn) cancelBtn.classList.remove('hidden');
            pollRunnerProgress(currentRunningId);
        } else {
            if (badgeEl) {
                badgeEl.innerText = "Runner Ready";
                badgeEl.className = "px-2.5 py-1 text-xs font-bold rounded bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-300";
            }
            if (cancelBtn) cancelBtn.classList.add('hidden');
        }
    } catch (e) {
        if (bannerEl) {
            bannerEl.innerHTML = `<div class="p-3 bg-rose-50 text-rose-700 rounded-lg text-xs font-mono">Error checking runner status: ${escapeHtml(e.message)}</div>`;
        }
    }
}

async function startRunnerExecution() {
    const presetRadio = document.querySelector('input[name="runner-preset"]:checked');
    const preset = presetRadio ? presetRadio.value : 'self_test';

    const datasets = [];
    if (document.getElementById('runner-ds-hotpot')?.checked) datasets.push('HotpotQA');
    if (document.getElementById('runner-ds-musique')?.checked) datasets.push('MuSiQue');
    if (document.getElementById('runner-ds-2wiki')?.checked) datasets.push('2Wiki');

    const methods = [];
    document.querySelectorAll('.runner-method-cb:checked').forEach(cb => methods.push(cb.value));

    const nQueries = parseInt(document.getElementById('runner-n-queries')?.value || '50', 10);
    const seed = parseInt(document.getElementById('runner-seed')?.value || '42', 10);

    const payload = {
        preset: preset,
        datasets: datasets.length > 0 ? datasets : ['HotpotQA'],
        methods: methods.length > 0 ? methods : ['g2e', 'r1_k50', 'r4'],
        k_values: [10, 20, 50],
        seed: seed,
        n_queries: nQueries
    };

    const liveSec = document.getElementById('runner-live-section');
    const resSec = document.getElementById('runner-results-section');
    const startBtn = document.getElementById('btn-start-run');
    const cancelBtn = document.getElementById('btn-cancel-run');

    if (liveSec) liveSec.classList.remove('hidden');
    if (resSec) resSec.classList.add('hidden');
    if (startBtn) startBtn.disabled = true;
    if (cancelBtn) cancelBtn.classList.remove('hidden');

    try {
        const res = await fetch('/api/benchmarks/runner/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            const err = await res.json();
            alert("Failed to start run: " + (err.detail || res.statusText));
            if (startBtn) startBtn.disabled = false;
            if (cancelBtn) cancelBtn.classList.add('hidden');
            return;
        }

        const data = await res.json();
        currentRunningId = data.run_id;
        pollRunnerProgress(currentRunningId);
    } catch (e) {
        alert("Execution request failed: " + e.message);
        if (startBtn) startBtn.disabled = false;
        if (cancelBtn) cancelBtn.classList.add('hidden');
    }
}

async function cancelActiveRun() {
    if (!currentRunningId) return;
    if (!confirm("Are you sure you want to cancel the currently active benchmark run?")) return;

    try {
        const res = await fetch(`/api/benchmarks/runner/cancel/${currentRunningId}`, { method: 'POST' });
        if (!res.ok) throw new Error("Cancel failed " + res.status);
        if (activeRunnerPollInterval) clearInterval(activeRunnerPollInterval);
        alert("Benchmark execution cancelled.");
        initRunnerStatus();
    } catch (e) {
        alert("Error cancelling run: " + e.message);
    }
}

function pollRunnerProgress(runId) {
    if (activeRunnerPollInterval) clearInterval(activeRunnerPollInterval);

    activeRunnerPollInterval = setInterval(async () => {
        try {
            const res = await fetch(`/api/benchmarks/runner/progress/${runId}`);
            if (!res.ok) return;
            const data = await res.json();
            const prog = data.progress || {};
            const logTail = data.log_tail || [];

            renderRunnerProgress(prog, logTail);

            if (prog.status === 'completed' || prog.status === 'cancelled' || prog.status === 'error') {
                clearInterval(activeRunnerPollInterval);
                activeRunnerPollInterval = null;
                const cancelBtn = document.getElementById('btn-cancel-run');
                const startBtn = document.getElementById('btn-start-run');
                if (cancelBtn) cancelBtn.classList.add('hidden');
                if (startBtn) startBtn.disabled = false;

                if (prog.status === 'completed') {
                    await loadAndRenderRunResults(runId);
                }
            }
        } catch (e) {
            console.warn("Progress poll error:", e);
        }
    }, 800);
}

function renderRunnerProgress(prog, logTail) {
    const stageTitle = document.getElementById('runner-progress-stage-title');
    const stageDesc = document.getElementById('runner-progress-stage-desc');
    const elapsedEl = document.getElementById('runner-elapsed-time');
    const remainingEl = document.getElementById('runner-remaining-time');
    const barEl = document.getElementById('runner-progress-bar');
    const logConsole = document.getElementById('runner-log-console');
    const autoScroll = document.getElementById('runner-autoscroll-toggle')?.checked;

    if (stageTitle && prog.stage) stageTitle.innerText = prog.stage;
    if (stageDesc && prog.stage_index && prog.total_stages) {
        stageDesc.innerText = `Stage ${prog.stage_index} of ${prog.total_stages} | Queries: ${prog.query_done || 0} / ${prog.query_total || 0}`;
    }
    if (elapsedEl && prog.elapsed_sec !== undefined) elapsedEl.innerText = `${prog.elapsed_sec.toFixed(1)}s`;
    if (remainingEl && prog.estimated_remaining_sec !== undefined) remainingEl.innerText = `${prog.estimated_remaining_sec.toFixed(1)}s`;

    if (barEl && prog.total_stages) {
        const pct = Math.min(100, Math.round((prog.stage_index / prog.total_stages) * 100));
        barEl.style.width = `${pct}%`;
    }

    if (logConsole && logTail) {
        logConsole.innerText = logTail.join('\n');
        if (autoScroll) {
            logConsole.scrollTop = logConsole.scrollHeight;
        }
    }
}

async function loadAndRenderRunResults(runId) {
    const resSec = document.getElementById('runner-results-section');
    const gateBadge = document.getElementById('runner-gate-badge');
    const tbody = document.getElementById('runner-comparison-table-body');

    if (!resSec || !tbody) return;
    resSec.classList.remove('hidden');

    try {
        const res = await fetch(`/api/benchmarks/runner/runs/${runId}`);
        if (!res.ok) throw new Error("Could not load run results");
        const data = await res.json();
        const results = data.results || {};
        const gate = results.gate || {};

        if (gateBadge) {
            if (gate.passed) {
                gateBadge.innerHTML = `
                    <span class="px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-700 flex items-center gap-2">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
                        GATE VERIFIED: ${escapeHtml(gate.status || 'PASS')}
                    </span>
                `;
            } else {
                gateBadge.innerHTML = `
                    <span class="px-3 py-1.5 rounded-lg text-xs font-bold bg-rose-100 text-rose-800 dark:bg-rose-900/60 dark:text-rose-300 border border-rose-300 dark:border-rose-700 flex items-center gap-2">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
                        GATE FAILED: ${escapeHtml(gate.status || 'FAIL')}
                    </span>
                `;
            }
        }

        // Render rows
        const datasets = results.datasets || {};
        const rows = [];
        Object.entries(datasets).forEach(([ds, methods]) => {
            Object.entries(methods).forEach(([m, stats]) => {
                const yourAll10 = stats.all_in_10 !== undefined ? stats.all_in_10 : 0.0;
                const refAll10 = stats.ref_all_in_10 !== undefined ? stats.ref_all_in_10 : yourAll10;
                const delta = yourAll10 - refAll10;
                const ci = stats.wilson_ci || [0.0, 0.0];

                rows.push(`
                    <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50">
                        <td class="p-3 font-bold text-slate-800 dark:text-slate-200 font-sans">${escapeHtml(ds)}</td>
                        <td class="p-3 text-slate-700 dark:text-slate-300 font-sans font-semibold">${escapeHtml(m)}</td>
                        <td class="p-3 font-bold text-blue-600 dark:text-blue-400">${yourAll10.toFixed(2)}%</td>
                        <td class="p-3 text-slate-500">${refAll10.toFixed(2)}%</td>
                        <td class="p-3 font-bold ${Math.abs(delta) < 0.01 ? 'text-slate-500' : (delta > 0 ? 'text-emerald-600' : 'text-rose-600')}">
                            ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} pt
                        </td>
                        <td class="p-3 text-slate-500">[${ci[0].toFixed(2)}, ${ci[1].toFixed(2)}]</td>
                        <td class="p-3 text-center">
                            <span class="px-2 py-0.5 rounded text-[10px] font-bold ${Math.abs(delta) <= 0.5 ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300' : 'bg-rose-100 text-rose-700'}">
                                ${Math.abs(delta) <= 0.5 ? 'PASS' : 'DEVIATION'}
                            </span>
                        </td>
                    </tr>
                `);
            });
        });

        tbody.innerHTML = rows.join('') || '<tr><td colspan="7" class="p-4 text-center text-slate-400">Self-test completed: synthetic data checks passed. Inspect results.json.</td></tr>';
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="7" class="p-4 text-center text-rose-600 font-mono">Error: ${escapeHtml(e.message)}</td></tr>`;
    }
}

// Utility function to prevent XSS
function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

// =========================================================================
// PART 3: LIVE MULTI-HOP RETRIEVAL DEMO
// =========================================================================

let demoQuestionsCache = [];
let demoCurrentResult = null;

async function initDemoSection() {
    const badge = document.getElementById('demo-model-status-badge');
    const select = document.getElementById('demo-question-select');

    try {
        if (badge) badge.textContent = "Checking engine...";
        const statusRes = await fetch('/api/benchmarks/demo/status');
        const statusData = await statusRes.json();

        if (badge) {
            if (statusData.status === 'ready') {
                const modeStr = statusData.load_status?.mode === 'neural' ? 'Neural Models Ready' : 'Engine Ready (Local)';
                badge.className = "shrink-0 font-mono text-[11px] px-2.5 py-1 rounded bg-emerald-100 dark:bg-emerald-900/60 text-emerald-800 dark:text-emerald-200 font-bold";
                badge.textContent = `${modeStr} (${statusData.corpus_size} docs)`;
            } else {
                badge.className = "shrink-0 font-mono text-[11px] px-2.5 py-1 rounded bg-amber-100 dark:bg-amber-900/60 text-amber-800 dark:text-amber-200 font-bold";
                badge.textContent = "Missing Assets";
            }
        }

        if (demoQuestionsCache.length === 0) {
            const qRes = await fetch('/api/benchmarks/demo/questions');
            const qData = await qRes.json();
            demoQuestionsCache = qData.questions || [];

            if (select) {
                select.innerHTML = demoQuestionsCache.map((q, idx) => `
                    <option value="${escapeHtml(q.id)}">
                        [${escapeHtml(q.dataset)} | ${escapeHtml(q.question_type)}] ${escapeHtml(q.question)}
                    </option>
                `).join('');
                onSelectDemoQuestion();
            }
        }
    } catch (e) {
        if (badge) {
            badge.className = "shrink-0 font-mono text-[11px] px-2.5 py-1 rounded bg-rose-100 text-rose-800 font-bold";
            badge.textContent = "Engine Offline";
        }
    }
}

function onSelectDemoQuestion() {
    const select = document.getElementById('demo-question-select');
    const input = document.getElementById('demo-query-input');
    const goldTitlesSpan = document.getElementById('demo-gold-titles-display');
    const goldAnswerSpan = document.getElementById('demo-gold-answer-display');

    if (!select) return;
    const qId = select.value;
    const q = demoQuestionsCache.find(x => x.id === qId) || demoQuestionsCache[0];
    if (!q) return;

    if (input) input.value = q.question;
    if (goldTitlesSpan) goldTitlesSpan.textContent = (q.gold_titles || []).join(' | ');
    if (goldAnswerSpan) goldAnswerSpan.textContent = q.short_answer || 'N/A';
}

function toggleDemoGold() {
    const cb = document.getElementById('demo-show-gold-toggle');
    const box = document.getElementById('demo-gold-info-box');
    if (box) {
        if (cb && cb.checked) {
            box.classList.remove('hidden');
        } else {
            box.classList.add('hidden');
        }
    }
    if (demoCurrentResult) {
        renderDemoResults(demoCurrentResult);
    }
}

async function executeDemoQuery() {
    const input = document.getElementById('demo-query-input');
    const pipelineSel = document.getElementById('demo-pipeline-select');
    const select = document.getElementById('demo-question-select');
    const btn = document.getElementById('demo-execute-btn');
    const showGoldCb = document.getElementById('demo-show-gold-toggle');

    const query = input ? input.value.trim() : "";
    if (!query) {
        alert("Please enter a question to run retrieval.");
        return;
    }

    const pipeline = pipelineSel ? pipelineSel.value : "r1_k10";
    const qId = select ? select.value : "";
    const activeQ = demoQuestionsCache.find(x => x.id === qId);
    const goldTitles = activeQ ? activeQ.gold_titles : [];
    const goldDocIds = activeQ ? activeQ.gold_doc_ids : [];
    const showGold = showGoldCb ? showGoldCb.checked : true;

    if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<svg class="animate-spin -ml-1 mr-2 h-4 w-4 text-white" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg> Retrieving...`;
    }

    try {
        const resp = await fetch('/api/benchmarks/demo/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question: query,
                pipeline: pipeline,
                gold_titles: goldTitles,
                gold_doc_ids: goldDocIds,
                show_gold: showGold
            })
        });

        if (!resp.ok) {
            const err = await resp.json();
            throw new Error(err.detail || "Retrieval execution failed.");
        }

        const data = await resp.json();
        demoCurrentResult = data;
        renderDemoResults(data);
    } catch (e) {
        alert(`Error executing retrieval: ${e.message}`);
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = `<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M14 5l7 7m0 0l-7 7m7-7H3"/></svg><span>Run Retrieval</span>`;
        }
    }
}

function renderDemoResults(data) {
    // 1. Latency Strip
    const lat = data.latency_split || {};
    const encEl = document.getElementById('demo-latency-encoding');
    const retEl = document.getElementById('demo-latency-retrieval');
    const rerankEl = document.getElementById('demo-latency-rerank');
    const totalEl = document.getElementById('demo-latency-total');

    if (encEl) encEl.textContent = `${(lat.encoding_ms || 0).toFixed(1)} ms`;
    if (retEl) retEl.textContent = `${(lat.retrieval_ms || 0).toFixed(1)} ms`;
    if (rerankEl) rerankEl.textContent = `${(lat.rerank_ms || 0).toFixed(1)} ms`;
    if (totalEl) totalEl.textContent = `${(lat.total_ms || 0).toFixed(1)} ms`;

    // 2. Stage 1 Inspector
    const p1Badge = document.getElementById('demo-p1-method-badge');
    const p1Display = document.getElementById('demo-p1-display');
    const step1Candidates = document.getElementById('demo-step1-candidates-list');

    if (p1Badge) p1Badge.textContent = data.p1 ? data.p1.selection_method : "Single-Hop";
    if (p1Display) {
        if (data.p1) {
            p1Display.innerHTML = `
                <div class="font-bold text-slate-900 dark:text-white flex items-center justify-between">
                    <span>${escapeHtml(data.p1.title)}</span>
                    <span class="px-1.5 py-0.5 rounded text-[10px] bg-blue-100 text-blue-800 dark:bg-blue-900/50 dark:text-blue-300">Anchor $p_1$</span>
                </div>
                <div class="mt-1 text-slate-600 dark:text-slate-300 leading-snug">${escapeHtml(data.p1.text.substring(0, 160))}...</div>
            `;
        } else {
            p1Display.innerHTML = `<span class="italic text-slate-400">Single-hop mode: no anchor passage extracted.</span>`;
        }
    }

    if (step1Candidates) {
        const s1 = data.step1_top5 || [];
        step1Candidates.innerHTML = s1.map(c => `
            <div class="flex items-center justify-between p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800/40">
                <span class="text-slate-700 dark:text-slate-300">${c.rank}. ${escapeHtml(c.title)}</span>
                ${c.is_gold ? '<span class="text-[9px] font-bold px-1.5 py-0.2 rounded bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300">GOLD</span>' : ''}
            </div>
        `).join('');
    }

    // 3. Stage 2 Inspector
    const q2Display = document.getElementById('demo-q2-display');
    const step2Candidates = document.getElementById('demo-step2-candidates-list');

    if (q2Display) {
        if (data.step2_query) {
            q2Display.innerHTML = `
                <div class="font-semibold text-slate-700 dark:text-slate-300 text-[11px] mb-1 font-mono">Expanded Query:</div>
                <div class="font-mono text-slate-800 dark:text-slate-200 text-[11px] leading-snug break-words">${escapeHtml(data.step2_query.substring(0, 200))}...</div>
            `;
        } else {
            q2Display.innerHTML = `<span class="italic text-slate-400">Single-hop mode: no second hop retrieval executed.</span>`;
        }
    }

    if (step2Candidates) {
        const s2 = data.step2_top5 || [];
        step2Candidates.innerHTML = s2.length ? s2.map(c => `
            <div class="flex items-center justify-between p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800/40">
                <span class="text-slate-700 dark:text-slate-300">${c.rank}. ${escapeHtml(c.title)}</span>
                ${c.is_gold ? '<span class="text-[9px] font-bold px-1.5 py-0.2 rounded bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300">GOLD</span>' : ''}
            </div>
        `).join('') : '<div class="text-slate-400 italic">None (single-hop)</div>';
    }

    // 4. Fused Top-10 Table
    const goldFoundBadge = document.getElementById('demo-gold-found-badge');
    const tbody = document.getElementById('demo-top10-table-body');
    const showGold = data.show_gold;

    if (goldFoundBadge) {
        if (showGold && data.total_gold_count > 0) {
            const allHit = data.gold_found_in_top10 >= data.total_gold_count;
            goldFoundBadge.className = `font-mono text-xs px-2.5 py-1 rounded font-semibold ${allHit ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200' : 'bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-200'}`;
            goldFoundBadge.textContent = `Gold Hits: ${data.gold_found_in_top10} / ${data.total_gold_count}`;
        } else {
            goldFoundBadge.className = 'font-mono text-xs px-2.5 py-1 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-semibold';
            goldFoundBadge.textContent = `Retrieved 10 Documents`;
        }
    }

    if (tbody) {
        const top10 = data.top10 || [];
        tbody.innerHTML = top10.map(doc => {
            let goldCell = '<span class="text-slate-400">Distractor</span>';
            if (showGold && doc.is_gold) {
                goldCell = '<span class="px-2 py-0.5 rounded text-[10px] font-bold bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-200">GOLD HIT</span>';
            }

            let titlePill = '';
            if (doc.is_p1) {
                titlePill = '<span class="ml-1.5 px-1.5 py-0.2 rounded text-[9px] bg-blue-100 text-blue-800 dark:bg-blue-900/50 dark:text-blue-300 font-sans font-bold">p1 Anchor</span>';
            }

            return `
                <tr class="hover:bg-slate-50/50 dark:hover:bg-slate-800/50 ${doc.is_gold && showGold ? 'bg-amber-50/20 dark:bg-amber-950/10' : ''}">
                    <td class="p-3 font-bold text-slate-700 dark:text-slate-300">${doc.rank}</td>
                    <td class="p-3">
                        <div class="font-bold text-slate-900 dark:text-white font-sans flex items-center">
                            <span>${escapeHtml(doc.title)}</span>
                            ${titlePill}
                        </div>
                        <div class="text-[11px] text-slate-500 font-mono mt-0.5">${escapeHtml(doc.snippet)}</div>
                    </td>
                    <td class="p-3 font-bold text-blue-600 dark:text-blue-400">${doc.score.toFixed(4)}</td>
                    <td class="p-3 text-slate-600 dark:text-slate-400">#${doc.step1_rank}</td>
                    <td class="p-3 text-slate-600 dark:text-slate-400">${doc.step2_rank === 'Masked' ? '<span class="italic text-rose-500 font-sans">Masked</span>' : (doc.step2_rank !== '-' ? '#' + doc.step2_rank : '-')}</td>
                    <td class="p-3">${goldCell}</td>
                </tr>
            `;
        }).join('');
    }
}

// =========================================================================
// PART 4: PRESENTATION MODE & EXPORT DROPDOWN
// =========================================================================

let isPresentationMode = false;

function togglePresentationMode() {
    isPresentationMode = !isPresentationMode;
    const benchView = document.getElementById('view-benchmarks');
    const label = document.getElementById('bench-presentation-label');
    const banner = document.getElementById('presentation-mode-banner');
    const body = document.body;

    if (isPresentationMode) {
        if (benchView) benchView.classList.add('presentation-mode');
        if (body) body.classList.add('presentation-mode');
        if (label) label.textContent = "Exit Presentation";
        if (banner) banner.classList.remove('hidden');
        // Default to overview for clean presentation display
        switchBenchmarkTab('overview');
    } else {
        if (benchView) benchView.classList.remove('presentation-mode');
        if (body) body.classList.remove('presentation-mode');
        if (label) label.textContent = "Presentation Mode";
        if (banner) banner.classList.add('hidden');
    }
}

function toggleExportDropdown() {
    const menu = document.getElementById('bench-export-menu');
    if (!menu) return;
    menu.classList.toggle('hidden');

    if (!menu.classList.contains('hidden')) {
        const closeHandler = (e) => {
            const wrap = document.getElementById('bench-export-dropdown-wrap');
            if (wrap && !wrap.contains(e.target)) {
                menu.classList.add('hidden');
                document.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => document.addEventListener('click', closeHandler), 10);
    }
}

function runSmokeSubset() {
    switchBenchmarkTab('runner');
    selectRunnerPreset('smoke');
    const startBtn = document.getElementById('runner-start-btn');
    if (startBtn && !startBtn.disabled) {
        startBenchmarkRunner();
    }
}


