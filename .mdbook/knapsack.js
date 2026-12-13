const maxGridItems = 200;
const solverUrl = "https://unpkg.com/or-tools-wasm@2.2.1/cp-sat";

// The same module runs in the book and in its dedicated solver worker.
function initPage() {
    const demo = document.querySelector("#knapsack");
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
      <section id="packing" aria-label="Knapsack challenge"></section>
    `;
    const [pythonTab, jsTab, reset] = demo.querySelectorAll(".languages button");
    const packing = createPackingDemo(demo.querySelector("#packing"));
    const solve = demo.querySelector(".solve");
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
await solver.solve(model);

console.log("Optimal selection:", xs.flatMap((x, i) => solver.value(x) ? [i] : []));
console.log("Total packed value:", solver.objectiveValue.toFixed(1));`;

    editor.value = source;
    panel.before(python);
    panel.after(liveResult);
    output.classList.add("solver-output");
    output.title = "Live solve time excludes the download and one-time solver warm-up.";
    output.setAttribute("role", "status");
    const sample = output.textContent.trimEnd() + "\nSolve time: 0.01 seconds";

    const optimum = JSON.parse(sample.match(/\[.*\]/)[0]);
    let otherPack = [];

    function currentCode() {
        return panel.hidden ? source : editor.value;
    }

    function showJavaScript(active) {
        if (active === !panel.hidden) return;
        const previous = packing.manualSelection();
        python.hidden = active;
        panel.hidden = reset.hidden = !active;
        pythonTab.setAttribute("aria-pressed", String(!active));
        jsTab.setAttribute("aria-pressed", String(active));
        if (active) render();
        if (editor.value !== source) preview(otherPack);
        otherPack = previous;
    }

    pythonTab.onclick = () => showJavaScript(false);
    jsTab.onclick = () => showJavaScript(true);
    reset.onclick = () => {
        editor.value = source;
        render();
        preview([]);
        editor.focus();
    };

    function preview(selection) {
        const code = currentCode();
        const original = code === source;
        output.textContent = original ? sample : "Select Solve to run the edited model.";
        packing.show(readInputs(code), { target: original ? optimum : null, selection });
    }
    preview();

    const runner = createRunner();
    function setBusy(busy) {
        editor.readOnly = busy;
        for (const button of [pythonTab, jsTab, reset]) button.disabled = busy;
        packing.setBusy(busy);
        solve.textContent = busy ? "Stop" : "Solve";
    }

    async function run() {
        const code = currentCode();
        // Keep the result box in place while the worker runs, even for wrapped lines.
        output.style.minHeight = output.getBoundingClientRect().height + "px";
        output.textContent = "";
        setBusy(true);
        solve.onclick = runner.stop;
        try {
            const result = await runner.run(code, phase => {
                download.textContent = phase === "download" ? "Downloading solver..."
                    : phase === "warmup" ? "Warming up solver..." : "Solving…";
            });
            output.textContent = result.message;
            packing.show(result.instance, { solved: true });
        } catch (error) {
            output.textContent = error.message;
            packing.show(readInputs(code));
        } finally {
            output.style.minHeight = "";
            download.textContent = "";
            setBusy(false);
            solve.onclick = run;
        }
    }
    solve.onclick = run;
    example.classList.add("knapsack-static");
    result.classList.add("knapsack-static");
    demo.hidden = false;
}

// Preview literal assignments without executing user code on the page.
// The worker returns evaluated inputs after a solve, including computed arrays.
function readInputs(code) {
    const inputs = {};
    const assignment = /^\s*(?:const|let|var)\s+(weights|values|capacity)\s*=\s*(\[[\d,\s-]*\]|-?\d+)\s*(?:;|$)/gm;
    for (const [, name, literal] of code.matchAll(assignment)) {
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

    function run(code, progress) {
        return new Promise((resolve, reject) => {
            rejectRun = reject;
            progress(worker ? "solving" : "download");
            worker ??= new Worker(import.meta.url, { type: "module" });
            worker.onerror = event => stop(event.message || "Could not start the JavaScript worker.");
            worker.onmessage = ({ data }) => {
                switch (data?.type) {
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

const instructions = "Pack the most value you can within the weight limit. Then click Solve to compare.";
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

function createPackingDemo(card) {
    card.innerHTML = `
      <header>
        <strong>Can you beat CP-SAT?</strong>
        <button class="playground-toggle" aria-controls="knapsack-playground"></button>
      </header>
      <div id="knapsack-playground">
        <div class="description"></div>
        <div class="packing-layout">
          <div>
            <div class="items" role="group" aria-label="Items by index. Use arrow keys to navigate and Space to pack or unpack."></div>
            <div class="item-info"></div>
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
      </div>
      <footer>
        <span class="feedback" role="status"></span>
        <small class="download" role="status"></small>
        <span class="pack-actions">
          <button class="empty">Empty pack</button>
          <button class="solve">Solve</button>
        </span>
      </footer>`;

    const toggle = card.querySelector(".playground-toggle");
    const content = card.querySelector("#knapsack-playground");
    const description = card.querySelector(".description");
    const layout = card.querySelector(".packing-layout");
    const grid = card.querySelector(".items");
    const info = card.querySelector(".item-info");
    const sky = card.querySelector(".drop-zone");
    const empty = card.querySelector(".empty");
    const feedback = card.querySelector(".feedback");

    function expand(open) {
        content.hidden = !open;
        card.classList.toggle("expanded", open);
        toggle.setAttribute("aria-expanded", String(open));
        toggle.textContent = open ? "Hide interactive demo" : "Show interactive demo";
    }
    toggle.onclick = () => expand(content.hidden);
    expand(location.hash === "#packing" || location.hash === "#knapsack-playground");

    function dropIntoPack(index) {
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
        const token = document.createElement("span");
        token.className = "packing-token";
        token.textContent = index;
        sky.append(token);
        // Start just above the platypus, regardless of the page's scroll position.
        const fall = token.animate([
            { top: "-8%", transform: "rotate(-45deg)" },
            { top: "28%", transform: "rotate(12deg)" },
        ], { duration: 400, easing: "ease-in" });
        fall.onfinish = () => token.remove();
    }

    let instance;
    let best;
    let manual = false;
    const packed = new Set();

    function sum(indices, data) {
        let total = 0;
        for (const i of indices) total += data[i];
        return total;
    }

    function update() {
        const { weights, values, capacity } = instance;
        const weight = sum(packed, weights);
        const value = sum(packed, values);
        const left = capacity - weight;
        card.classList.toggle("over", left < 0);
        card.querySelector(".weight").textContent = `Weight ${format(weight)} / ${format(capacity)}`;
        const percent = weight > capacity ? 100 : 100 * weight / Math.max(1, capacity);
        card.querySelector(".meter div").style.width = percent + "%";
        card.querySelector(".totals").textContent = `${packed.size} of ${weights.length} packed · Value ${format(value)}`;
        feedback.textContent = left < 0 ? `${format(-left)} over the limit`
            : value === best ? "Optimal pack!" : `${format(left)} weight left`;
    }

    function itemButton(weight, i) {
        const value = instance.values[i];
        const button = document.createElement("button");
        button.textContent = i;
        button.tabIndex = i === 0 ? 0 : -1;
        button.setAttribute("aria-pressed", String(packed.has(i)));
        button.setAttribute("aria-label", `Item ${i}, weight ${weight}, value ${value}`);
        const inspect = () => {
            info.textContent = `Item ${i}   ·   Weight ${weight}   ·   Value ${value}`;
        };
        button.onpointerenter = inspect;
        button.onfocus = () => {
            grid.querySelector('[tabindex="0"]').tabIndex = -1;
            button.tabIndex = 0;
            inspect();
        };
        button.onclick = () => {
            inspect();
            manual = true;
            if (packed.has(i)) packed.delete(i);
            else {
                packed.add(i);
                dropIntoPack(i);
            }
            button.setAttribute("aria-pressed", String(packed.has(i)));
            description.textContent = instructions;
            update();
        };
        return button;
    }

    grid.onkeydown = event => {
        const i = Number(event.target.textContent);
        const last = grid.childElementCount - 1;
        const next = {
            ArrowLeft: i - 1, ArrowRight: i + 1, ArrowUp: i - 10, ArrowDown: i + 10,
            Home: 0, End: last,
        }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        event.stopPropagation(); // Keep mdBook from navigating to another chapter.
        grid.children[Math.max(0, Math.min(next, last))].focus();
    };

    empty.onclick = () => {
        for (const i of packed) grid.children[i].setAttribute("aria-pressed", "false");
        packed.clear();
        manual = false;
        description.textContent = instructions;
        update();
    };

    function show(data, { target, selection, solved = false } = {}) {
        let error = data ? inputError(data) : solved
            ? "The demo needs weights, values and capacity to display this program."
            : "Select Solve to visualize the computed inputs.";
        if (!error && data.weights.length > maxGridItems) {
            error = `The grid supports up to ${maxGridItems} items. You can still solve the full model.`;
        }
        layout.hidden = empty.hidden = feedback.hidden = Boolean(error);
        description.textContent = error || instructions;
        if (error) {
            manual = false;
            instance = null;
            return;
        }

        const sameItems = instance && ["weights", "values"].every(key =>
            instance[key].length === data[key].length && data[key].every((v, i) => v === instance[key][i]));
        const sameProblem = sameItems && data.capacity === instance.capacity;
        const compare = solved && sameProblem && manual && !content.hidden && data.selection;
        if (compare) {
            const previous = sum(packed, data.values);
            const score = sum(data.selection, data.values);
            description.textContent = sum(packed, data.weights) > data.capacity
                ? `Your pack exceeded the weight limit. CP-SAT packed a value of ${format(score)}.`
                : `Your pack scored ${format(previous)}. CP-SAT scored ${format(score)}.`;
        }

        instance = data;
        if (!sameItems) {
            grid.replaceChildren(...data.weights.map(itemButton));
            info.textContent = "Select a number to pack or unpack it.";
        }
        if (solved || selection || !sameItems || (!manual && packed.size)) {
            packed.clear();
            const chosen = solved ? data.selection : selection;
            chosen?.forEach(i => {
                if (i < data.weights.length) packed.add(i);
            });
            manual = !solved && packed.size > 0;
            for (const button of grid.children) {
                button.setAttribute("aria-pressed", String(packed.has(Number(button.textContent))));
            }
        }
        const optimal = data.status === "OPTIMAL" ? data.selection : target;
        best = optimal && sum(optimal, data.values);
        update();
    }

    function setBusy(busy) {
        toggle.disabled = busy;
        grid.inert = busy;
        empty.disabled = busy;
    }

    return { show, setBusy, manualSelection: () => manual ? [...packed] : [] };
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
        await new CpSolver().solve(model);
        ready = true;
        postMessage({ type: "solving" });
    }

    self.onmessage = async ({ data: { type, code } }) => {
        if (type !== "run") return;
        const lines = [];
        const stringify = value => Array.isArray(value) ? `[${value.join(", ")}]` : String(value);
        self.writeLine = (...args) => lines.push(args.map(stringify).join(" "));
        const module = new Blob([
            "const console = { ...globalThis.console, log: self.writeLine };\n",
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
