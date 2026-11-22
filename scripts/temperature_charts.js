(() => {
    const {panels, threshold} = JSON.parse(
        document.querySelector("#temperature-chart-data").textContent
    );
    const plot = {left: 60, right: 500, top: 14, bottom: 225};
    const width = plot.right - plot.left;
    const height = plot.bottom - plot.top;
    const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
    const metricUnit = key => key === "temp" || key === "delta" ? "°C" : key === "bandwidth" ? "GB/s" : "W";
    const significant = (value, digits = 3) => Number(value.toPrecision(digits));

    function verticalAxis(metric, low, high) {
        const span = high - low;
        const thermal = metric === "temp" || metric === "delta";
        const scale = thermal && span < .1 ? (span < .0001 ? 1e6 : 1e3) : 1;
        const origin = metric === "temp" && scale > 1 ? Math.round((low + high) * 50) / 100 : 0;
        const unit = scale === 1e6 ? "µ°C" : scale === 1e3 ? "m°C" : metricUnit(metric);
        const decimals = clamp(1 - Math.floor(Math.log10(span * scale / 4)), 0, 3);
        return {
            label: metric === "temp" && scale > 1 ? `${unit} relative to ${origin} °C` : unit,
            tick: value => String(Number(((value - origin) * scale).toFixed(decimals))),
        };
    }

    function formatMetric(key, value) {
        if (key === "temp") return `${value.toFixed(3)} °C`;
        if (key === "delta") {
            const magnitude = Math.abs(value);
            if (magnitude > 0 && magnitude < .001) return `${significant(value * 1e6)} µ°C`;
            if (magnitude > 0 && magnitude < 1) return `${significant(value * 1e3)} m°C`;
            return `${significant(value)} °C`;
        }
        return key === "bandwidth" ? `${value.toFixed(2)} GB/s` : `${value.toFixed(3)} W`;
    }

    function svgNode(type, attributes, label) {
        const node = document.createElementNS("http://www.w3.org/2000/svg", type);
        for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
        if (label !== undefined) node.textContent = label;
        return node;
    }

    function initializeChart(chart, series, index) {
        const svg = chart.querySelector("svg");
        const epochLabel = chart.querySelector(".temperature-epoch");
        const values = chart.querySelector(".temperature-values");
        const controls = chart.querySelector(".temperature-controls");
        const selector = controls.querySelector("[data-metric]");
        const native = Boolean(selector);
        let metric = "temp";
        let reference = threshold;
        const epochs = [...new Set(series.flatMap(line => line.samples.map(([epoch]) => epoch)))];
        epochs.sort((a, b) => a - b);
        const full = {
            first: epochs[0],
            last: Math.max(epochs[0] + 1, epochs.at(-1)),
            cold: 0,
            hot: 0,
        };
        const events = new Set();
        for (const line of series) {
            line.detail = new Map(line.samples.map(([epoch, , extra]) => [epoch, extra]));
            let previous;
            for (const [epoch, , extra] of line.samples) {
                if (extra && (extra.warmup || (previous && (
                    previous.phase !== extra.phase || JSON.stringify(previous.refresh) !== JSON.stringify(extra.refresh))))) {
                    events.add(epoch);
                }
                previous = extra;
            }
            const entry = document.createElement("li");
            const legend = document.createElement("span");
            legend.textContent = line.label;
            legend.style.borderLeft = `3px solid ${line.color}`;
            legend.style.paddingLeft = ".4rem";
            line.readout = document.createElement("span");
            entry.append(legend, line.readout);
            values.append(entry);
        }
        let view;
        let selected = epochs[0];
        let start = null;
        let crosshair;
        let selection;
        let visibleEpochs;
        const x = epoch => plot.left + width * (epoch - view.first) / (view.last - view.first);
        const y = temp => plot.bottom - height * (temp - view.cold) / (view.hot - view.cold);
        const epochAt = svgX => view.first + (svgX - plot.left) / width * (view.last - view.first);
        const tempAt = svgY => view.cold + (plot.bottom - svgY) / height * (view.hot - view.cold);
        const inside = point => point.x >= plot.left && point.x <= plot.right &&
            point.y >= plot.top && point.y <= plot.bottom;

        function pointer(event) {
            return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
        }

        function inspect(target) {
            selected = visibleEpochs.reduce((best, epoch) =>
                Math.abs(epoch - target) < Math.abs(best - target) ? epoch : best, visibleEpochs[0] ?? target);
            const recorded = visibleEpochs.length > 0;
            const marker = events.has(selected) ? " · phase or refresh change" : "";
            epochLabel.textContent = recorded ? `Epoch ${selected}${marker}` : "No recorded epochs in view";
            crosshair.setAttribute("visibility", recorded ? "visible" : "hidden");
            crosshair.setAttribute("x1", x(selected));
            crosshair.setAttribute("x2", x(selected));
            for (const line of series) {
                const value = recorded ? line.values.get(selected) : undefined;
                const detail = line.detail.get(selected);
                const point = value === undefined ? "—" : formatMetric(metric, value);
                const intervals = detail?.refresh.flatMap(channel => channel ?? []);
                line.readout.textContent = detail
                    ? `${point} · ${significant(detail.time_us, 4)} µs` +
                      (metric === "power" ? "" : ` · ${formatMetric("power", detail.power)}`) +
                      (metric === "bandwidth" ? "" : ` · ${formatMetric("bandwidth", detail.bandwidth)}`) +
                      (detail.phase ? ` · ${detail.phase}` : "") +
                      (intervals.length ? ` · nREFI ${intervals.join("/") } ticks` : "")
                    : point;
            }
        }

        function draw() {
            visibleEpochs = epochs.filter(epoch => epoch >= view.first && epoch <= view.last);
            svg.replaceChildren();
            const append = (type, attributes, label) => svg.appendChild(svgNode(type, attributes, label));
            const clipId = `temperature-plot-${index}`;
            const clip = append("clipPath", {id: clipId});
            clip.append(svgNode("rect", {x: plot.left, y: plot.top, width, height}));
            append("rect", {x: plot.left, y: plot.top, width, height, fill: "#f8fafc", stroke: "#cbd5e1"});

            const axis = verticalAxis(metric, view.cold, view.hot);
            for (let tick = 0; tick <= 4; tick++) {
                const temperature = view.cold + (view.hot - view.cold) * tick / 4;
                const gy = y(temperature);
                append("line", {x1: plot.left, x2: plot.right, y1: gy, y2: gy, stroke: "#e2e8f0"});
                append("text", {x: plot.left - 8, y: gy + 4, "text-anchor": "end", "font-size": 12},
                    axis.tick(temperature));
            }
            const epochStep = Math.max(1, Math.ceil((view.last - view.first) / 4));
            for (let epoch = Math.ceil(view.first); epoch <= view.last; epoch += epochStep) {
                append("text", {x: x(epoch), y: 245, "text-anchor": "middle", "font-size": 12}, epoch);
            }
            append("text", {x: (plot.left + plot.right) / 2, y: 266, "text-anchor": "middle", "font-size": 13}, "Epoch");
            append("text", {x: 8, y: 11, "font-size": 11}, axis.label);

            const curves = append("g", {"clip-path": `url(#${clipId})`});
            if (reference !== null && reference >= view.cold && reference <= view.hot) {
                curves.append(svgNode("line", {
                    x1: plot.left, x2: plot.right, y1: y(reference), y2: y(reference),
                    stroke: "#b45309", "stroke-dasharray": "5 4",
                }));
            }
            for (const epoch of events) {
                curves.append(svgNode("line", {
                    x1: x(epoch), x2: x(epoch), y1: plot.top, y2: plot.bottom,
                    stroke: "#94a3b8", "stroke-dasharray": "2 4",
                }));
            }
            for (const line of series) {
                const points = [...line.values].map(([epoch, value]) => `${x(epoch)},${y(value)}`);
                if (points.length === 1) {
                    const [[epoch, value]] = line.values;
                    curves.append(svgNode("circle", {cx: x(epoch), cy: y(value), r: 3, fill: line.color}));
                } else if (points.length > 1) {
                    curves.append(svgNode("polyline", {
                        points: points.join(" "), fill: "none", stroke: line.color, "stroke-width": 2,
                    }));
                }
            }
            crosshair = append("line", {y1: plot.top, y2: plot.bottom, stroke: "#475569", "stroke-dasharray": "3 4"});
            selection = append("rect", {fill: "#60a5fa", opacity: .3, visibility: "hidden"});
            inspect(selected);
            const unchanged = Object.keys(full).every(key => full[key] === view[key]);
            controls.querySelector('[data-zoom="out"]').disabled = unchanged;
            controls.querySelector('[data-zoom="reset"]').disabled = unchanged;
        }

        function setWindow(first, last, cold, hot) {
            function fit(low, high, min, max, smallest) {
                const span = clamp(high - low, smallest, max - min);
                const start = clamp((low + high - span) / 2, min, max - span);
                return [start, start + span];
            }
            [view.first, view.last] = fit(first, last, full.first, full.last, 1);
            [view.cold, view.hot] = fit(cold, hot, full.cold, full.hot, 1e-10);
            draw();
        }

        controls.addEventListener("click", event => {
            const action = event.target.dataset.zoom;
            if (action === "reset") {
                view = {...full};
                draw();
            } else if (action === "in" || action === "out") {
                const factor = action === "in" ? .65 : 1 / .65;
                const dx = (view.last - view.first) * (factor - 1) / 2;
                const dy = (view.hot - view.cold) * (factor - 1) / 2;
                setWindow(view.first - dx, view.last + dx, view.cold - dy, view.hot + dy);
            }
        });
        function selectMetric(key) {
            metric = key;
            reference = key === "temp" ? threshold : key === "delta" ? 0 : null;
            let min = key === "delta" ? 0 : Infinity;
            let max = key === "delta" ? 0 : -Infinity;
            for (const line of series) {
                line.values = new Map();
                for (const [epoch, temp, detail] of line.samples) {
                    const value = key === "temp" ? temp : detail[key];
                    if (!Number.isFinite(value)) continue;
                    line.values.set(epoch, value);
                    min = Math.min(value, min);
                    max = Math.max(value, max);
                }
            }
            if (!Number.isFinite(min)) { min = 0; max = 0; }
            if (!native) {
                min = Math.min(min, threshold);
                max = Math.max(max, threshold);
            }
            const pad = native ? Math.max((max - min) * .08, Math.abs(max) * 1e-9, 1e-9) : .5;
            full.cold = min - pad;
            full.hot = max + pad;
            view = {...full, first: view?.first ?? full.first, last: view?.last ?? full.last};
            draw();
        }
        selector?.addEventListener("change", () => selectMetric(selector.value));
        svg.addEventListener("pointerdown", event => {
            const point = pointer(event);
            if (event.button === 0 && inside(point)) {
                start = point;
                svg.setPointerCapture(event.pointerId);
            }
        });
        svg.addEventListener("pointermove", event => {
            const point = pointer(event);
            if (start) {
                const endX = clamp(point.x, plot.left, plot.right);
                const endY = clamp(point.y, plot.top, plot.bottom);
                selection.setAttribute("x", Math.min(start.x, endX));
                selection.setAttribute("y", Math.min(start.y, endY));
                selection.setAttribute("width", Math.abs(start.x - endX));
                selection.setAttribute("height", Math.abs(start.y - endY));
                selection.setAttribute("visibility", "visible");
            }
            if (inside(point)) inspect(epochAt(point.x));
        });
        svg.addEventListener("pointerup", event => {
            if (!start) return;
            const point = pointer(event);
            const dx = clamp(point.x, plot.left, plot.right) - start.x;
            const dy = clamp(point.y, plot.top, plot.bottom) - start.y;
            if (Math.abs(dx) > 6 && Math.abs(dy) > 6) {
                setWindow(epochAt(start.x + Math.min(0, dx)), epochAt(start.x + Math.max(0, dx)),
                    tempAt(start.y + Math.max(0, dy)), tempAt(start.y + Math.min(0, dy)));
            } else {
                inspect(epochAt(point.x));
            }
            start = null;
            selection.setAttribute("visibility", "hidden");
        });
        svg.addEventListener("pointercancel", () => {
            start = null;
            selection.setAttribute("visibility", "hidden");
        });
        svg.addEventListener("keydown", event => {
            if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
            event.preventDefault();
            if (!visibleEpochs.length) return;
            const next = visibleEpochs.indexOf(selected) + (event.key === "ArrowLeft" ? -1 : 1);
            inspect(visibleEpochs[clamp(next, 0, visibleEpochs.length - 1)]);
        });
        selectMetric("temp");
        if (native) initializeHeatmap(chart, series);
    }

    function initializeHeatmap(chart, series) {
        const select = chart.querySelector("[data-mesh-config]");
        const slider = chart.querySelector("[data-mesh-epoch]");
        const label = chart.querySelector("[data-mesh-label]");
        const table = chart.querySelector(".temperature-heatmap table");
        let min = Infinity;
        let max = -Infinity;
        series.forEach((line, index) => {
            const option = document.createElement("option");
            option.value = index;
            option.textContent = line.label;
            select.append(option);
            for (const [,, detail] of line.samples) {
                for (const value of detail.mesh.flat()) {
                    min = Math.min(min, value);
                    max = Math.max(max, value);
                }
            }
        });
        function render() {
            const line = series[Number(select.value)];
            slider.max = line.samples.length - 1;
            const [epoch, , detail] = line.samples[Number(slider.value)];
            label.textContent = `Epoch ${epoch} · shared scale ${min.toFixed(3)}–${max.toFixed(3)} °C`;
            table.replaceChildren();
            const header = table.insertRow();
            for (const title of ["Layer", "Q0", "Q1", "Q2", "Q3"]) {
                const col = document.createElement("th");
                col.scope = "col";
                col.textContent = title;
                header.append(col);
            }
            for (let layer = detail.mesh.length - 1; layer >= 0; layer--) {
                const row = table.insertRow();
                row.insertCell().textContent = layer;
                for (const temp of detail.mesh[layer]) {
                    const cell = row.insertCell();
                    cell.textContent = temp.toFixed(3);
                    cell.title = formatMetric("temp", temp);
                    const fraction = max === min ? .5 : (temp - min) / (max - min);
                    cell.style.backgroundColor = `hsl(${220 * (1 - fraction)} 76% 88%)`;
                }
            }
        }
        select.addEventListener("change", render);
        slider.addEventListener("input", render);
        render();
    }

    document.querySelectorAll(".temperature-chart").forEach((chart, index) => {
        initializeChart(chart, panels[index], index);
    });
})();
