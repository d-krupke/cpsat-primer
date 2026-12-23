import { sampleLog } from "./knapsack-log.js";

const maxTableItems = 10_000;
const rowLimit = 100;
const solverUrl = "https://unpkg.com/or-tools-wasm@2.2.1/cp-sat";

// The same module runs in the book and in its dedicated solver worker.
function initPage() {
    const demo = document.querySelector("#knapsack");
    // A failed stylesheet would leave duplicate examples on the page.
    if (!demo || !getComputedStyle(demo).getPropertyValue("--knapsack-styles")) return;
    // Keep the original Markdown blocks untouched for print and the static fallback.
    const example = demo.previousElementSibling;
    const result = document.querySelector("#knapsack ~ pre");
    const python = example.cloneNode(true);
    const liveResult = result.cloneNode(true);
    const output = liveResult.querySelector("code");
    demo.innerHTML = `
      <div class="languages" role="group" aria-label="Example language">
        <button aria-pressed="true">Python</button>
        <button aria-pressed="false">JavaScript</button>
        <button class="reset" hidden>Reset</button>
      </div>
      <pre class="js-editor" hidden><code class="hljs language-javascript" aria-hidden="true"></code><textarea
        aria-label="Editable JavaScript" spellcheck="false" wrap="off"></textarea></pre>
      <section id="packing" aria-label="Knapsack example"></section>
    `;
    const [pythonTab, jsTab, reset] = demo.querySelectorAll(".languages button");
    const packing = createPackingDemo(demo.querySelector("#packing"), editInputs);
    const solveButtons = demo.querySelectorAll(".solve");
    const download = demo.querySelector(".download");
    const panel = demo.querySelector(".js-editor");
    const editor = panel.querySelector("textarea");
    const highlight = panel.querySelector(".hljs");
    // mdBook delegates copy clicks and reads the highlighted code block.
    const copyButtons = python.querySelector(".buttons");
    if (copyButtons) panel.prepend(copyButtons.cloneNode(true));

    // The highlighted layer sizes the editor, including a final empty line.
    function render() {
        const text = editor.value + "\n";
        if (window.hljs?.getLanguage("javascript")) {
            highlight.innerHTML = hljs.highlight("javascript", text, true).value;
        } else {
            highlight.textContent = text;
        }
    }

    editor.addEventListener("input", () => {
        render();
        preview();
    });
    editor.addEventListener("scroll", () => {
        highlight.scrollLeft = editor.scrollLeft;
    });

    // Reserve space for the horizontal scrollbar on systems where it takes up a row.
    new ResizeObserver(() => {
        panel.style.paddingBottom = (editor.offsetHeight - editor.clientHeight) + "px";
    }).observe(editor);

    // Share the input literals with the Python example, keeping the JS self-contained.
    const assignments = python.querySelector("code").textContent.split("\n")
        .filter(line => /^(weights|values|capacity) = /.test(line));
    const inputs = assignments.map(line => `const ${line};`).join("\n");

    const source = `import { CpModel, CpSolver, weightedSum } from "${solverUrl}";  // npm install or-tools-wasm

// Specifying the input
${inputs}

// Now we solve the problem
const model = new CpModel();
const xs = weights.map((_, i) => model.newBoolVar("x_" + i));

const accumulatedWeight = weightedSum(xs, weights);
model.add(accumulatedWeight.le(capacity));
const accumulatedValue = weightedSum(xs, values);
model.maximize(accumulatedValue);

const solver = new CpSolver();
solver.parameters.logSearchProgress = true;
solver.logCallback = console.debug;
await solver.solve(model);

console.log("Optimal selection:", xs.flatMap((x, i) => solver.value(x) ? [i] : []));
console.log("Total packed value:", solver.objectiveValue.toFixed(1));`;

    editor.value = source;
    panel.before(python);
    demo.querySelector(".solver-panel").append(liveResult);
    output.classList.add("solver-output");
    output.id = "knapsack-output";
    const logToggle = demo.querySelector(".log-toggle");
    function expandLog(expanded) {
        output.classList.toggle("expanded", expanded);
        logToggle.setAttribute("aria-expanded", String(expanded));
        logToggle.textContent = expanded ? "Hide Log" : "Full Log";
        output.scrollTop = expanded && !output.hasAttribute("aria-busy") ? 0 : output.scrollHeight;
    }
    logToggle.onclick = () => expandLog(!output.classList.contains("expanded"));
    output.ontransitionend = () => {
        if (!output.classList.contains("expanded")) output.scrollTop = output.scrollHeight;
    };
    output.tabIndex = 0;
    output.title = "Live solve time excludes the download and one-time solver warm-up.";
    output.setAttribute("role", "status");
    const sample = output.textContent.trimEnd() + "\nSolve time: 0.009 seconds";
    const optimum = JSON.parse(sample.match(/\[.*\]/)[0]);
    const sampleDetails = document.createElement("span");
    sampleDetails.className = "sample-log";
    sampleDetails.textContent = `${sampleLog}\n\n`;

    function currentCode() {
        return panel.hidden ? source : editor.value;
    }

    function showJavaScript(active) {
        if (active === !panel.hidden) return;
        python.hidden = active;
        panel.hidden = reset.hidden = !active;
        pythonTab.setAttribute("aria-pressed", String(!active));
        jsTab.setAttribute("aria-pressed", String(active));
        if (active) render();
        if (editor.value !== source) preview();
    }

    pythonTab.onclick = () => showJavaScript(false);
    jsTab.onclick = () => showJavaScript(true);
    reset.onclick = () => {
        editor.value = source;
        render();
        preview();
        editor.focus();
    };

    function canEditInputs() {
        // Keep a reader’s JavaScript edits intact while viewing the Python example.
        return !panel.hidden || editor.value === source;
    }

    function preview() {
        const code = currentCode();
        const original = code === source;
        const data = readInputs(code);
        if (original) {
            data.selection = optimum;
            output.replaceChildren(sampleDetails, sample);
            output.scrollTop = 0;
        } else {
            output.textContent = "Select Solve to run the edited model.";
        }
        packing.preview(data, canEditInputs());
    }

    function editInputs(data) {
        const code = currentCode();
        const updated = code.replace(assignment, (_, prefix, name) => {
            const value = data[name];
            return prefix + (Array.isArray(value) ? "[" + value.join(", ") + "]" : value);
        });
        if (panel.hidden) showJavaScript(true);
        editor.value = updated;
        render();
        preview();
    }

    const runner = createRunner();
    function setBusy(busy) {
        editor.readOnly = busy;
        for (const button of [pythonTab, jsTab, reset]) button.disabled = busy;
        packing.setBusy(busy);
        demo.classList.toggle("solving", busy);
        for (const button of solveButtons) {
            button.textContent = busy ? "Stop" : "Solve";
            button.onclick = busy ? runner.stop : run;
        }
    }

    function appendOutput(parent, content) {
        // Follow the live output unless the reader has scrolled back.
        const follow = output.scrollHeight - output.clientHeight - output.scrollTop < 2;
        parent.append(content);
        if (follow) output.scrollTop = output.scrollHeight;
    }

    async function run() {
        if (!packing.validateInputs()) return;
        const code = currentCode();
        const log = document.createElement("span");
        log.setAttribute("aria-live", "off");
        const summary = document.createElement("span");
        summary.className = "solver-summary";
        output.setAttribute("aria-busy", "true");
        output.replaceChildren(log);
        setBusy(true);
        try {
            const result = await runner.run(code, phase => {
                download.textContent = phase === "download" ? "Downloading solver..."
                    : phase === "warmup" ? "Warming up solver..." : "Solving…";
            }, message => appendOutput(log, message + "\n"));
            summary.textContent = result.message;
            packing.showSolution(result.instance, canEditInputs() && Boolean(readInputs(code)));
        } catch (error) {
            summary.textContent = error.message;
            packing.preview(readInputs(code), canEditInputs());
        } finally {
            appendOutput(output, summary);
            output.removeAttribute("aria-busy");
            download.textContent = "";
            setBusy(false);
        }
    }
    setBusy(false);
    example.classList.add("knapsack-static");
    result.classList.add("knapsack-static");
    demo.hidden = false;
    preview();
}

// Preview literal assignments without executing user code on the page.
// The worker returns evaluated inputs after a solve, including computed arrays.
const assignment = /^([ \t]*(?:const|let|var)\s+(weights|values|capacity)\s*=\s*)(\[[\d,\s-]*\]|-?\d+)(?=\s*(?:;|$))/gm;
function readInputs(code) {
    const inputs = {};
    for (const [, , name, literal] of code.matchAll(assignment)) {
        if (name in inputs) return null;
        try {
            inputs[name] = JSON.parse(literal.replace(/,\s*\]/, "]"));
        } catch {
            return null;
        }
    }
    return Object.keys(inputs).length === 3 ? inputs : null;
}

// Keep one runtime warm. Discard a failed worker so a retry can fetch the CDN module again.
function createRunner() {
    let worker;
    let rejectRun;
    function stop(message = "Stopped.") {
        worker?.terminate();
        worker = undefined;
        rejectRun(new Error(message));
    }

    function run(code, progress, onLog) {
        return new Promise((resolve, reject) => {
            rejectRun = reject;
            progress(worker ? "solving" : "download");
            worker ??= new Worker(import.meta.url, { type: "module" });
            worker.onerror = event => stop(event.message || "Could not start the JavaScript worker.");
            worker.onmessage = ({ data }) => {
                switch (data?.type) {
                    case "log": onLog(data.message); break;
                    case "warmup":
                    case "solving": progress(data.type); break;
                    case "result": resolve(data); break;
                    case "error": reject(new Error(data.message)); break;
                    case "load-error": stop(data.message); break;
                }
            };
            worker.postMessage({ type: "run", code });
        });
    }
    return { run, stop: () => stop() };
}

const format = n => n.toLocaleString("en-US");

function inputError(instance) {
    const { weights, values, capacity } = instance;
    if (!Array.isArray(weights) || !Array.isArray(values)) return "Use arrays for weights and values.";
    if (weights.length !== values.length) return "Each item needs one weight and one value.";
    if (!Number.isSafeInteger(capacity) || capacity < 0) return "Capacity must be a nonnegative integer.";
    if (!weights.every(w => Number.isSafeInteger(w) && w >= 0) || !values.every(Number.isSafeInteger)) {
        return "Weights must be nonnegative integers and values must be integers.";
    }
}

function createPackingDemo(card, edit) {
    card.innerHTML = `
      <section class="solver-panel" aria-label="Solver output">
        <div class="pack-actions">
          <small class="download" role="status"></small>
          <button class="log-toggle" aria-controls="knapsack-output" aria-expanded="false">Full Log</button>
          <button class="solve">Solve</button>
        </div>
      </section>
      <details>
        <summary class="playground-toggle">Explore the knapsack problem</summary>
        <div class="description"></div>
        <div class="controls">
          <div class="fields">
            <label>Items <input name="count" type="number" min="0" max="${maxTableItems}"></label>
            <label>Capacity <input name="capacity" type="number" min="0"></label>
          </div>
          <div class="pack-actions">
            <button class="randomize" title="Generate new weights and values">Randomize</button>
            <button class="clear" title="Empty the backpack and keep the inputs">Unpack all</button>
            <button class="solve">Solve</button>
          </div>
        </div>
        <div class="packing-layout">
          <div class="items">
            <table>
              <thead><tr><th>Item</th><th>Weight</th><th>Value</th><th>Packed</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
          <div class="hiker">
            <div class="pack-art">
              <img src="knapsack_platypus.webp" width="452" height="480"
                   alt="A platypus wearing an open canvas backpack">
              <div class="drop-zone" aria-hidden="true"></div>
            </div>
            <div class="score" role="status">
              <div class="weight"></div>
              <div class="meter"><div></div></div>
              <div class="totals"></div>
            </div>
          </div>
        </div>
      </details>`;
    const details = card.querySelector("details");
    const description = card.querySelector(".description");
    const controls = card.querySelector(".controls");
    const count = controls.querySelector("[name=count]");
    const capacity = controls.querySelector("[name=capacity]");
    const randomize = card.querySelector(".randomize");
    const clear = card.querySelector(".clear");
    const layout = card.querySelector(".packing-layout");
    const rows = card.querySelector("tbody");
    const list = card.querySelector(".items");
    let offset = 0;
    const sky = card.querySelector(".drop-zone");
    let instance;
    let editable = false;
    // A missing selection means the edited instance has not been packed yet.
    let packed = null;

    function animateCoins(amount, direction) {
        sky.replaceChildren();
        const out = direction === "out";
        if (!details.open || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
        // A short cascade keeps the opening visible even for large solutions.
        const count = Math.min(amount, 7);
        const between = (min, max) => min + Math.random() * (max - min);
        for (let i = 0; i < count; i++) {
            const token = document.createElement("span");
            token.className = "packing-token";
            token.style.width = between(6.5, 8.5) + "%";
            sky.append(token);

            // The dark opening spans roughly 59–76% of the illustration.
            const landing = between(63, 69);
            const start = landing + (out ? between(3, 14) : between(-10, 5));
            const tilt = between(-35, 35);
            const turn = between(-80, 80);
            const height = between(-2, 5);
            // Give the coin a visible edge as it turns, and accelerate only the fall.
            const frames = Array.from({ length: 13 }, (_, step) => {
                const t = step / 12;
                const face = .2 + .8 * Math.abs(Math.cos(t * Math.PI));
                return {
                    left: start + (landing - start) * t + "%",
                    top: height + (29 - height) * t * t + "%",
                    opacity: Math.min(1, t * 5),
                    transform: `rotate(${tilt + turn * t}deg) scaleX(${face})`,
                };
            });
            const flight = token.animate(frames, {
                duration: between(280, 360), delay: i * 75 + between(0, 20), fill: "backwards",
                direction: out ? "reverse" : "normal",
            });
            flight.onfinish = () => token.remove();
        }
    }

    function change(input) {
        if (!input.reportValidity()) return;
        const value = input.valueAsNumber;
        if (input === count) resize(value, instance);
        else if (input === capacity) instance.capacity = value;
        else instance[input.name][input.closest("tr").dataset.index] = value;
        edit(instance);
    }

    function resize(size, existing) {
        for (const [key, max] of [["weights", 1000], ["values", 100]]) {
            const old = existing?.[key];
            instance[key] = Array.from({ length: size }, (_, i) =>
                old?.[i] ?? 1 + Math.floor(Math.random() * max));
        }
    }

    rows.onclick = event => {
        const row = event.target.closest("tr");
        if (!row || event.target.type === "number") return;
        const i = Number(row.dataset.index);
        packed ??= new Set();
        const removed = packed.delete(i);
        if (!removed) packed.add(i);
        renderSelection(row);
        renderScore();
        animateCoins(1, removed ? "out" : "in");
    };
    clear.onclick = () => {
        animateCoins(packed?.size ?? 0, "out");
        packed = new Set();
        for (const row of rows.children) renderSelection(row);
        renderScore();
    };
    details.onchange = event => {
        if (event.target.type === "number") change(event.target);
    };
    details.onkeydown = event => {
        if (event.target.tagName !== "INPUT") return;
        event.stopPropagation();
        if (event.key === "Enter") event.target.blur();
    };
    randomize.onclick = () => {
        resize(instance.weights.length);
        offset = 0;
        list.scrollTop = 0;
        edit(instance);
    };

    // Keep a buffer on each side of the viewport and retain overlapping rows
    // so a focused input stays editable while the list scrolls.
    function scrollItems() {
        if (!instance || !rows.firstChild) return;
        const height = rows.firstChild.getBoundingClientRect().height;
        if (!height) return;
        const first = Math.floor(list.scrollTop / height);
        const lastStart = Math.max(0, instance.weights.length - rowLimit);
        const start = Math.min(Math.max(0, first - 40), lastStart);
        if (start === offset) return;
        // The first and last windows can be less than a full batch apart.
        if (start === 0 || start === lastStart || Math.abs(start - offset) >= 20) renderRows(start);
    }
    list.onscroll = scrollItems;
    new ResizeObserver(() => {
        if (instance && list.clientHeight) renderRows();
    }).observe(list);

    function renderRows(start = offset) {
        const { weights, values } = instance;
        const end = Math.min(start + rowLimit, weights.length);
        for (const row of Array.from(rows.children)) {
            const i = Number(row.dataset.index);
            if (i < start || i >= end) {
                if (row.contains(document.activeElement)) document.activeElement.blur();
                row.remove();
            }
        }
        offset = start;
        for (let i = start; i < end; i++) {
            let row = rows.children[i - start];
            if (!row || Number(row.dataset.index) !== i) {
                row = rows.insertRow(i - start);
                row.dataset.index = i;
                row.innerHTML = `<th scope="row">${i}</th>
                    <td><input type="number" name="weights" min="0" aria-label="Weight of item ${i}"></td>
                    <td><input type="number" name="values" aria-label="Value of item ${i}"></td>
                    <td><input type="checkbox" aria-label="Pack item ${i}"></td>`;
            } else if (row.contains(document.activeElement) && document.activeElement.type === "number") {
                continue;
            }
            renderSelection(row);
            row.cells[1].firstElementChild.value = weights[i];
            row.cells[2].firstElementChild.value = values[i];
        }
        const height = rows.firstChild?.getBoundingClientRect().height || 0;
        rows.style.setProperty("--above", start * height + "px");
        rows.style.setProperty("--below", (weights.length - end) * height + "px");
        for (const input of details.querySelectorAll("input[type=number]")) {
            input.required = true;
            if (input !== count) input.max = Number.MAX_SAFE_INTEGER;
            if (input.name === "values") input.min = Number.MIN_SAFE_INTEGER;
            input.readOnly = !editable;
        }
    }

    function renderSelection(row) {
        const selected = packed?.has(Number(row.dataset.index)) ?? false;
        row.classList.toggle("packed", selected);
        row.cells[3].firstElementChild.checked = selected;
    }

    function renderScore() {
        const { weights, values, capacity } = instance;
        let weight = 0, value = 0;
        for (const i of packed ?? []) {
            weight += weights[i];
            value += values[i];
        }
        const over = weight > capacity;
        card.querySelector(".score").classList.toggle("over", over);
        card.querySelector(".weight").textContent =
            `Weight ${format(weight)} / ${format(capacity)}${over ? " · Over limit" : ""}`;
        card.querySelector(".meter div").style.width = 100 * weight / Math.max(1, capacity) + "%";
        card.querySelector(".totals").innerHTML = packed
            ? `${packed.size} of ${weights.length} packed · <strong>Value ${format(value)}</strong>`
            : "Select Solve to pack the items.";
    }

    function renderInstance() {
        description.textContent = editable
            ? "Click a row to pack or unpack an item. Editing the numbers updates the JavaScript example."
            : "Switch to the JavaScript tab to edit the inputs.";
        count.value = instance.weights.length;
        capacity.value = instance.capacity;
        randomize.disabled = !editable;
        renderRows(Math.min(offset, Math.max(0, instance.weights.length - rowLimit)));
        renderScore();
    }

    function tableError(data) {
        const error = inputError(data);
        if (error) return error;
        if (data.weights.length > maxTableItems) {
            return `The table supports up to ${maxTableItems} items. You can still solve the full model.`;
        }
    }

    function loadInstance(data, canEdit, missingMessage) {
        sky.replaceChildren();
        const error = data ? tableError(data) : missingMessage;
        controls.hidden = layout.hidden = Boolean(error);
        if (error) {
            instance = packed = null;
            description.textContent = error;
            return;
        }
        const { weights, values, capacity, selection } = data;
        instance = { weights, values, capacity };
        editable = canEdit;
        packed = selection ? new Set(selection) : null;
        renderInstance();
    }

    function preview(data, canEdit) {
        loadInstance(data, canEdit, "Select Solve to visualize the computed inputs.");
    }

    function showSolution(data, canEdit) {
        loadInstance(data, canEdit, "The demo needs weights, values and capacity to display this program.");
        if (packed) animateCoins(packed.size, "in");
    }

    function validateInputs() {
        // Invalid fields haven't been written back to the editor. Don't solve stale code.
        const invalid = instance && details.querySelector("input:invalid");
        if (!invalid) return true;
        details.open = true;
        return invalid.reportValidity();
    }

    function setBusy(busy) {
        count.disabled = capacity.disabled = busy;
        rows.inert = busy;
        randomize.inert = clear.disabled = busy;
    }

    return { preview, showSolution, setBusy, validateInputs };
}

function initWorker() {
    let ready = false;

    // Warm up a fixed, tiny knapsack so edited programs only execute once.
    async function prepareSolver() {
        const { CpModel, CpSolver, weightedSum, setCloudNoticeEnabled } = await import(solverUrl);
        setCloudNoticeEnabled(false);
        const model = new CpModel();
        const items = [0, 1, 2].map(i => model.newBoolVar("warmup_" + i));
        model.add(weightedSum(items, [2, 3, 4]).le(5));
        model.maximize(weightedSum(items, [3, 4, 5]));
        await model.validate(); // Loads the lazy WASM runtime.
        postMessage({ type: "warmup" });
        const solver = new CpSolver();
        solver.parameters.logSearchProgress = true;
        solver.logCallback = () => {};
        await solver.solve(model);
        ready = true;
        postMessage({ type: "solving" });
    }

    self.onmessage = async ({ data: { type, code } }) => {
        if (type !== "run") return;
        const lines = [];
        const stringify = value => Array.isArray(value) ? `[${value.join(", ")}]` : String(value);
        self.writeLine = (...args) => lines.push(args.map(stringify).join(" "));
        const module = new Blob([
            `const console = { ...globalThis.console, log: self.writeLine,
                debug: message => postMessage({ type: "log", message: String(message) }) };\n`,
            code,
            // A missing or renamed variable must not suppress the program's console output.
            `
            export function readPacking() {
                const status = typeof solver !== "undefined" ? solver.statusName?.() : null;
                const solved = status === "OPTIMAL" || status === "FEASIBLE";
                const selection = solved && Array.isArray(xs) && xs.length === weights.length
                    ? xs.flatMap((x, i) => solver.value(x) ? [i] : []) : null;
                return { weights, values, capacity, selection, status, wallTime: solved ? solver.wallTime : null };
            }`,
        ], { type: "text/javascript" });
        const url = URL.createObjectURL(module);
        try {
            if (!ready) await prepareSolver();
            const program = await import(url);
            const result = { type: "result", message: lines.join("\n") || "Finished without output." };
            try {
                const instance = program.readPacking();
                if (Number.isFinite(instance.wallTime)) {
                    result.message += `\nSolve time: ${instance.wallTime.toFixed(3)} seconds`;
                }
                postMessage({ ...result, instance });
            } catch {
                postMessage(result);
            }
        } catch (error) {
            if (!ready) {
                postMessage({ type: "load-error", message: "Could not load CP-SAT. Check your connection and try again. " + error });
            } else {
                const inputs = readInputs(code);
                const problem = inputs && inputError(inputs);
                postMessage({ type: "error", message: [...lines, problem || String(error)].join("\n") });
            }
        } finally {
            URL.revokeObjectURL(url);
        }
    };
}

if (typeof document === "undefined") initWorker();
else initPage();
