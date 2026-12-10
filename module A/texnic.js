"use strict";
const byId = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const token = document.querySelector('meta[name="module-b"]').content;
const objectLabels = {
    target_box_red: "Красный куб",
    target_box_green: "Зелёный куб",
    target_sphere: "Шар",
    pyr_l2_c0: "Верхний куб пирамиды"
};

const categories = { A: "А", B: "Б", C: "В", R: "Брак" };
const allowedPhases = {
    connect: ["disconnected"],
    on: ["off"],
    manual: ["ready", "pause"],
    pause: ["ready", "manual", "home", "auto", "auto_waiting"],
    home: ["ready", "manual", "pause"],
    off: ["ready", "manual", "pause"],
    reset: ["estop"]
};

const binButtons = {};
let current = {};
let axisMode;
let gesture = null;
let errorText = "";
let lastError = 0;
let lastEvents = "";

function text(id, value) {
    byId(id).textContent = value;
}

function notify(message) {
    errorText = message;
    lastError = Date.now();
    text("notice", message);
}

async function command(action, params = {}) {
    const response = await fetch("command", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Module-B": token },
        body: JSON.stringify({ action, ...params })
    });
    const reply = await response.json();
    if (!response.ok) {
        throw new Error(reply.error || "Команда отклонена");
    }
    return reply.result;
}

function run(action, params = {}) {
    return command(action, params).catch(error => notify(error.message));
}

function renderJointRows(rows) {
    const body = byId("joints");
    body.replaceChildren();
    for (const values of rows) {
        const row = body.insertRow();
        for (const value of values) {
            row.insertCell().textContent = value;
        }
    }
}

function finishGesture() {
    if (!gesture) return;
    const held = gesture;
    gesture = null;
    held.released = true;
    clearInterval(held.timer);
    if (held.id) run("stop", { gesture: held.id });
}

async function renewHold(held) {
    if (held.sending || held.released) return;
    held.sending = true;
    try {
        await command("hold", { gesture: held.id });
    } catch (error) {
        if (gesture === held) finishGesture();
        notify(error.message);
    } finally {
        held.sending = false;
    }
}

function holdButton(button, params, allowPulse = false) {
    const pulseSelected = () => allowPulse && byId("jogStyle").value === "pulse";
    button.addEventListener("click", () => {
        if (pulseSelected() && !button.disabled) run("pulse", params());
    });

    async function start(event) {
        if (pulseSelected() || button.disabled || gesture) return;
        if (event.type === "pointerdown" && event.button !== 0) return;
        event.preventDefault();
        if (event.type === "pointerdown") button.setPointerCapture(event.pointerId);

        const held = { released: false };
        gesture = held;
        try {
            held.id = await command("jog", params());
            if (held.released) {
                await command("stop", { gesture: held.id });
                return;
            }
            held.timer = setInterval(() => renewHold(held), 90);
        } catch (error) {
            if (gesture === held) finishGesture();
            notify(error.message);
        }
    }

    button.addEventListener("pointerdown", start);
    for (const event of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
        button.addEventListener(event, finishGesture);
    }
    button.addEventListener("keydown", event => {
        if (event.key === "Enter" && !event.repeat) start(event);
    });
    button.addEventListener("keyup", event => {
        if (event.key === "Enter") finishGesture();
    });
}

window.addEventListener("blur", finishGesture);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) finishGesture();
});

function makeAxes(mode) {
    axisMode = mode;
    const cartesian = mode === "MoveL";
    const labels = cartesian ? ["X", "Y", "Z"] : ["J1", "J2", "J3", "J4", "J5", "J6"];
    const speeds = cartesian ? [10, 25, 50, 100] : [2, 5, 10, 20];
    const unit = cartesian ? "мм/с" : "°/с";
    text("axis-label", cartesian ? "Декартовы оси · основание" : "Сочленения манипулятора");

    const speedSelect = byId("speed");
    speedSelect.replaceChildren(...speeds.map(speed => new Option(speed + " " + unit, speed)));
    const axes = byId("axes");
    axes.replaceChildren();
    for (const [axis, label] of labels.entries()) {
        const row = document.createElement("div");
        row.className = "axis";
        const name = document.createElement("b");
        name.textContent = label;
        row.append(name);
        for (const direction of [-1, 1]) {
            const button = document.createElement("button");
            button.textContent = (direction === 1 ? "+ " : "− ") + label;
            holdButton(button, () => ({ mode, axis, direction, value: Number(speedSelect.value) }), true);
            row.append(button);
        }
        axes.append(row);
    }
}

function formatNumber(value, scale = 1, places = 1) {
    return Number.isFinite(value) ? (value * scale).toFixed(places) : "—";
}

function renderStatus(state) {
    text("connection", state.connected ? "●  Связь с MotionCore" : "○  Без подключения");
    text("status", state.title + (state.pauseAfter ? " · затем пауза" : ""));
    byId("beacon").dataset.signal = state.color;

    const fileErrors = Object.values(state.errors).join(" · ");
    const recentError = Date.now() - lastError < 5000 ? errorText : "";
    text("notice", state.fault || fileErrors || recentError);
}

function renderControls(state) {
    for (const button of all("[data-act]")) {
        const action = button.dataset.act;
        button.disabled = action === "estop"
            ? !state.connected
            : !allowedPhases[action].includes(state.phase);
        if (action === "connect" || action === "reset") button.hidden = button.disabled;
    }

    if (axisMode !== state.mode) makeAxes(state.mode);
    const manual = state.phase === "manual";
    for (const button of all("[data-mode]")) {
        button.disabled = !manual;
        button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
    }
    for (const button of all("#axes button,[data-rail],[data-step]")) button.disabled = !manual;

    const canOperate = manual || state.phase === "ready";
    byId("grip").disabled = !canOperate || state.gripBusy;
    byId("belt").disabled = !canOperate;
}

function renderTelemetry(state) {
    const { grip, belt, rail, joints, ticks, tcp = [], objects = {} } = state.data;
    text("grip", grip ? "Открыть схват" : "Закрыть схват");
    text("belt", belt ? "Стоп" : "Пуск");
    const gripState = grip ? "Закрыт" : "Открыт";
    const beltState = belt ? "Команда «в движении»" : "Остановлен";
    text("gripState", state.connected ? gripState : "—");
    text("beltState", state.connected ? beltState : "—");
    const railMotion = state.moving === "rail" ? " · в движении" : "";
    text("rail", formatNumber(rail, 1000) + " мм" + railMotion);

    const degreesPerRadian = 180 / Math.PI;
    Array.from(byId("pose").children).forEach((item, index) => {
        const value = tcp[index];
        item.lastChild.textContent = index < 3
            ? formatNumber(value, 1000) + " мм"
            : formatNumber(value, degreesPerRadian) + "°";
    });
    const jointRows = Array.from({ length: 6 }, (_, index) => [
        "J" + (index + 1),
        formatNumber(joints?.[index], degreesPerRadian, 2),
        formatNumber(joints?.[index], 1, 4),
        ticks?.[index] ?? "—",
        "—"
    ]);
    renderJointRows(jointRows);

    let nearestDistance = Infinity;
    let nearestDescription = "";
    for (const [name, position] of Object.entries(objects)) {
        const label = objectLabels[name];
        const distance = Math.hypot(...position.map((value, index) => value - tcp[index]));
        if (distance < nearestDistance) {
            nearestDistance = distance;
            nearestDescription = `Ближайшая деталь: ${label} · высота центра ${formatNumber(position[2], 1000)} мм`;
        }
    }
    text("gripObject", nearestDescription);
}

function renderJournal(state) {
    const eventsKey = JSON.stringify(state.events.at(-1));
    if (eventsKey !== lastEvents) {
        lastEvents = eventsKey;
        const entries = [...state.events].reverse().map(([timestamp, message]) => {
            const line = document.createElement("div");
            line.className = "event";
            const time = document.createElement("time");
            time.dateTime = timestamp;
            time.textContent = timestamp.slice(11, 23);
            line.append(time, message);
            return line;
        });
        byId("events").replaceChildren(...entries);
    }
    for (const kind of ["log", "stats"]) byId(kind + "Link").hidden = !state.paths[kind];
    const paths = Object.values(state.paths);
    text("files", paths.length ? "Автосохранение · " + paths.join(" / ") : "");
}

function render(state) {
    current = state;
    renderAuto(state);
    renderStatus(state);
    renderControls(state);
    renderTelemetry(state);
    renderJournal(state);
}

function showOffline() {
    finishGesture();
    text("connection", "○  Нет связи с панелью");
    text("status", "Нет связи");
    text("notice", "Связь прервана. Показания устарели.");
    byId("beacon").dataset.signal = "unknown";
    for (const bin of Object.values(binButtons)) {
        bin.row.classList.remove("waiting");
        bin.alarm.hidden = true;
    }
    const controls = "[data-act],#axes button,[data-mode],[data-step],[data-rail],#grip,#belt,#auto button,#auto select";
    for (const button of all(controls)) button.disabled = true;
}

async function poll() {
    try {
        const response = await fetch("state", { cache: "no-store", signal: AbortSignal.timeout(3500) });
        if (!response.ok) throw new Error("Нет ответа");
        render(await response.json());
    } catch {
        showOffline();
    } finally {
        setTimeout(poll, 180);
    }
}

function bindNavigation() {
    const tabs = all("[data-tab]");
    for (const tab of tabs) {
        tab.onclick = () => {
            finishGesture();
            for (const view of all(".view")) view.hidden = view.id !== tab.dataset.tab;
            for (const item of tabs) {
                if (item === tab) item.setAttribute("aria-current", "page");
                else item.removeAttribute("aria-current");
            }
        };
    }
}

function bindMotionControls() {
    for (const button of all("[data-act]")) {
        button.onclick = () => {
            finishGesture();
            run(button.dataset.act);
        };
    }
    for (const button of all("[data-mode]")) {
        button.onclick = () => {
            finishGesture();
            run("mode", { mode: button.dataset.mode });
        };
    }
    for (const id of ["grip", "belt"]) {
        byId(id).onclick = () => run(id, { on: !current.data[id] });
    }
    for (const button of all("[data-rail]")) {
        holdButton(button, () => ({
            mode: "rail", axis: 0, direction: Number(button.dataset.rail), value: Number(byId("railV").value)
        }));
    }
    for (const button of all("[data-step]")) {
        button.onclick = () => run("rail_step", {
            mode: "rail", direction: Number(button.dataset.step), value: Number(byId("railStep").value)
        });
    }
}

function setupBins() {
    for (const category of ["A", "B", "C"]) {
        const row = byId("bins").insertRow();
        row.insertCell().textContent = categories[category];

        const count = document.createElement("span");
        const alarm = document.createElement("span");
        alarm.className = "bin-alarm";
        alarm.textContent = "Переполнение";
        alarm.hidden = true;
        row.insertCell().append(count, alarm);

        const button = document.createElement("button");
        button.textContent = "Новая тара";
        button.disabled = true;
        button.setAttribute("aria-label", "Новая тара категории " + categories[category]);
        button.onclick = () => run("auto_empty", { category });
        row.insertCell().append(button);
        binButtons[category] = { row, count, alarm, button };
    }
}

async function sessionFile(action) {
    const input = byId("autoPath");
    const entered = input.value;
    const path = entered.trim();
    if (!path) {
        text("sessionStatus", "Введите имя файла сессии.");
        return;
    }
    try {
        const file = await command(action, { path });
        const saving = action === "auto_save";
        if (saving && input.value === entered && typeof file === "string" && !file.startsWith("/")) {
            input.value = file;
        }
        const status = saving ? "Сессия сохранена" : "Сессия загружена";
        text("sessionStatus", status + " · " + (file || path));
    } catch (error) {
        text("sessionStatus", error.message);
    }
}

function bindAutoControls() {
    for (const button of all("[data-category]")) {
        button.onclick = () => run("queue_add", { category: button.dataset.category });
    }
    byId("removeLast").onclick = () => run("queue_remove");
    byId("clearQueue").onclick = () => run("queue_clear");
    byId("autoStart").onclick = () => run("auto_start");
    byId("pickMode").onchange = () => run("auto_mode", { mode: byId("pickMode").value });
    byId("demoA").onchange = () => run("auto_demo_a", { body: byId("demoA").value });
    byId("teach").onclick = () => run("auto_teach", { point: byId("teachPoint").value });
}

function renderAuto(state) {
    const auto = state.auto;
    if (!auto) return;
    const phase = state.phase;
    const active = Boolean(auto.active) || ["auto", "auto_waiting", "auto_full", "auto_paused"].includes(phase);
    const controlsLocked = active || ["home", "stopping"].includes(phase);
    const mode = auto.mode || auto.source;

    const queueText = auto.queue.map(code => categories[code]).join(" → ");
    const queue = byId("autoQueue");
    if (queue.value !== queueText) queue.value = queueText;
    text("autoOperation", auto.operation || "Ожидание запуска");
    text("autoStart", phase === "auto_paused" ? "Продолжить движение" : "Начать движение по точкам");
    byId("autoStart").disabled = !state.connected || !["ready", "manual", "auto_paused"].includes(phase);
    byId("removeLast").disabled = !auto.queue.length;
    byId("clearQueue").disabled = !auto.queue.length && !active;
    for (const button of all("[data-category]")) button.disabled = false;

    for (const id of ["autoSave", "autoLoad", "pickMode", "demoA"]) byId(id).disabled = controlsLocked;
    byId("pickMode").value = mode;
    byId("demoAField").hidden = mode !== "demo";
    byId("demoA").value = auto.demo_a || "target_box_red";

    for (const [category, bin] of Object.entries(binButtons)) {
        const waiting = state.connected && phase === "auto_full" && auto.full === category;
        bin.row.classList.toggle("waiting", waiting);
        bin.count.textContent = auto.counts[category] + " / 4";
        bin.alarm.hidden = !waiting;
        bin.button.disabled = !auto.counts[category] || (active && !waiting);
    }

    const point = byId("teachPoint");
    point.disabled = active;
    byId("teach").disabled = !state.connected || !["ready", "manual"].includes(phase)
        || active || state.gripBusy || Boolean(state.moving);
    const points = auto.points || [];
    const recorded = Array.isArray(points) ? points.includes(point.value) : Object.hasOwn(points, point.value);
    text("pointStatus", recorded ? "Поза записана" : "Поза ещё не записана");
}

function setupPoseFields() {
    for (const label of ["X", "Y", "Z", "Rz", "Ry", "Rx"]) {
        const field = document.createElement("div");
        const name = document.createElement("small");
        const value = document.createElement("strong");
        name.textContent = label;
        value.textContent = "—";
        field.append(name, value);
        byId("pose").append(field);
    }
}

function bindFileControls() {
    byId("autoSave").onclick = () => sessionFile("auto_save");
    byId("autoLoad").onclick = () => sessionFile("auto_load");
    for (const button of all("[data-save]")) {
        const kind = button.dataset.save;
        button.onclick = () => run("save", { kind, path: byId(kind + "Path").value });
    }
}

function setupScene() {
    const url = new URL("https://xfpwtjw7ryt2ztaw.vm.motioncore.ru:3000/");
    if (location.hostname.endsWith(".vm.motioncore.ru")) url.hostname = location.hostname;
    byId("sceneLink").href = url.href;
    const frame = byId("sceneFrame");
    const panel = byId("scenePanel");
    const toggle = byId("sceneToggle");

    function show(visible) {
        panel.hidden = !visible;
        byId("station").classList.toggle("split", visible);
        toggle.textContent = visible ? "Скрыть 3D" : "Показать 3D";
        toggle.setAttribute("aria-pressed", String(visible));
        if (visible && !frame.hasAttribute("src")) frame.src = url.href;
    }

    new ResizeObserver(([entry]) => {
        const { width, height } = entry.contentRect;
        if (width <= 0 || height <= 0) return;
        const scale = Math.min(1, width / 1000);
        frame.style.width = width / scale + "px";
        frame.style.height = height / scale + "px";
        frame.style.transform = `scale(${scale})`;
    }).observe(byId("sceneViewport"));

    toggle.onclick = () => show(panel.hidden);
    show(window.innerWidth >= 1000);
}

bindNavigation();
bindMotionControls();
setupBins();
bindAutoControls();
setupPoseFields();
bindFileControls();
setupScene();
poll();