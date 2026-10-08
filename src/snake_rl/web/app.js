// UI coordination only. Start your study with engine.py, state.py, qnet.py, and train.py.
import { setPressed } from "./components.js";
import "./theme.js";
import { api, Channel } from "./transport.js";
import { BoardRenderer, ChannelInspector } from "./renderer.js";
import { TrainingCharts } from "./charts.js";

const $ = (id) => document.getElementById(id);
const number = (value) => Number(value || 0).toLocaleString();
const decimal = (value) =>
  value === null || value === undefined ? "—" : Number(value).toFixed(2);
const activeStatuses = new Set([
  "starting",
  "running",
  "evaluating",
  "stopping",
]);
const playRenderer = new BoardRenderer($("play-canvas"));
const trainingRenderer = new BoardRenderer($("train-canvas"));
const inspector = new ChannelInspector($("input-channels"));
let charts;
let mode = "manual",
  view = "play",
  gameFrame = null;
let selectedRun = "",
  liveStatus = { status: "idle" };
let toastTimer,
  historyGeneration = 0;
document.querySelectorAll("[data-view], [data-mode]").forEach((button) => {
  setPressed(
    button,
    button.classList.contains("active") ||
      button.classList.contains("selected"),
  );
});
const connections = { game: false, train: false };
let savedRuns = new Map();

function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $("toast").hidden = true;
  }, 5500);
}
function guarded(task) {
  return Promise.resolve()
    .then(task)
    .catch((error) => toast(error.message));
}
try {
  charts = new TrainingCharts();
} catch (error) {
  toast(error.message);
}

function connection(kind, ready) {
  connections[kind] = ready;
  const connected = connections.game && connections.train;
  $("connection-dot").classList.toggle("online", connected);
  $("connection-label").textContent = connected ? "Connected" : "Reconnecting";
  $("start-game").disabled = !connections.game;
  if (!connections.game) {
    $("pause-game").disabled = true;
    overlay($("play-overlay"), "Disconnected", "");
  }
}
function switchView(next) {
  if (next !== "play" && gameFrame && !gameFrame.paused && !gameFrame.game.done)
    pause(true);
  view = next;
  $("play-view").hidden = next !== "play";
  $("train-view").hidden = next !== "train";
  document.querySelectorAll("[data-view]").forEach((button) => {
    const selected = button.dataset.view === next;
    button.classList.toggle("active", selected);
    setPressed(button, selected);
  });
  playRenderer.resize();
  trainingRenderer.resize();
}
document
  .querySelectorAll("[data-view]")
  .forEach((button) =>
    button.addEventListener("click", () => switchView(button.dataset.view)),
  );

function overlay(element, title, copy, countdown = false) {
  element.hidden = !title;
  element.classList.toggle("countdown", countdown);
  element.replaceChildren();
  if (title) {
    const strong = document.createElement("strong");
    strong.textContent = title;
    const span = document.createElement("span");
    span.textContent = copy;
    element.append(strong, span);
  }
}
function send(command) {
  guarded(() => gameChannel.send(command));
}
function configure() {
  if (!connections.game) return;
  if (mode === "checkpoint" && !$("policy-checkpoint").value) {
    overlay($("play-overlay"), "No checkpoint", "");
    $("start-game").disabled = true;
    return;
  }
  $("start-game").disabled = false;
  gameChannel.send({
    type: "configure",
    mode,
    size: Number($("play-size").value),
    speed: Number($("play-speed").value),
    ...(mode === "checkpoint"
      ? {
          run_id: $("policy-run").value,
          checkpoint: $("policy-checkpoint").value,
        }
      : {}),
  });
}
function setMode(next) {
  mode = next;
  document.querySelectorAll("[data-mode]").forEach((button) => {
    const selected = button.dataset.mode === next;
    button.classList.toggle("selected", selected);
    setPressed(button, selected);
  });
  $("policy-picker").hidden = next !== "checkpoint";
  $("q-panel").hidden = next !== "checkpoint";
  $("keyboard-help").hidden = next !== "manual";
  $("play-size").disabled = next === "checkpoint";
  configure();
}
document
  .querySelectorAll("[data-mode]")
  .forEach((button) =>
    button.addEventListener("click", () => setMode(button.dataset.mode)),
  );
$("play-size").addEventListener("change", configure);
$("play-speed").valueFormatter = (value) => `${value} Hz`;
$("play-speed").addEventListener("input", () => {
  const speed = Number($("play-speed").value);
  $("speed-value").textContent = `${speed} Hz`;
  send({ type: "speed", speed });
});
function startGame() {
  if ($("start-game").disabled) return;
  send({ type: "start" });
  $("play-canvas").focus({ preventScroll: true });
  if (matchMedia("(max-width: 640px)").matches)
    $("play-stage").scrollIntoView({ block: "center", behavior: "smooth" });
}
$("start-game").addEventListener("click", startGame);
function pause(paused) {
  send({ type: "pause", paused });
}
$("pause-game").addEventListener("click", () => {
  pause(!gameFrame?.paused);
  $("play-canvas").focus({ preventScroll: true });
});

function bestScore(size, score) {
  try {
    const key = `snake-lab-best-${size}`;
    const best = Math.max(Number(localStorage.getItem(key) || 0), score);
    localStorage.setItem(key, best);
    return best;
  } catch {
    return score;
  }
}
function showQ(values) {
  $("q-values").replaceChildren();
  if (!values) return;
  const min = Math.min(...values),
    max = Math.max(...values),
    chosen = values.indexOf(max);
  values.forEach((value, i) => {
    const row = document.createElement("div");
    row.className = `q-row${i === chosen ? " chosen" : ""}`;
    const label = document.createElement("span");
    label.textContent = ["Forward", "Left", "Right"][i];
    const track = document.createElement("div");
    track.className = "q-track";
    const fill = document.createElement("i");
    fill.style.width = `${20 + (80 * (value - min)) / Math.max(max - min, 0.00001)}%`;
    track.append(fill);
    const text = document.createElement("strong");
    text.textContent = decimal(value);
    row.append(label, track, text);
    $("q-values").append(row);
  });
}
function endLabel(game) {
  if (game.reason === "board_filled") return "Board complete";
  if (game.reason === "starvation") return "Food timeout";
  if (game.reason !== "collision") return "Game over";
  // A collision snapshot retains the last valid head cell. Classify the
  // attempted move for display; the Python engine decides whether it is legal.
  const [dx, dy] = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ][game.direction];
  const [x, y] = game.snake[0];
  return x + dx < 0 || x + dx >= game.size || y + dy < 0 || y + dy >= game.size
    ? "Wall collision"
    : "Self collision";
}

function gameMessage(frame) {
  if (frame.type === "error") {
    toast(frame.message);
    return;
  }
  if (frame.type !== "game") return;
  gameFrame = frame;
  playRenderer.feed(frame);
  inspector.feed(frame.game);
  const game = frame.game;
  $("play-score").textContent = String(game.score).padStart(2, "0");
  $("play-length").textContent = String(game.snake.length).padStart(2, "0");
  $("play-steps").textContent = String(game.steps).padStart(2, "0");
  $("play-best").textContent = String(
    bestScore(game.size, frame.mode === "manual" ? game.score : 0),
  ).padStart(2, "0");
  $("board-label").textContent = `${game.size} × ${game.size}`;
  $("pause-game").disabled = game.done || (!game.steps && frame.paused);
  $("pause-game").replaceChildren(
    document.createTextNode(frame.paused ? "Resume" : "Pause"),
  );
  showQ(frame.q_values);
  if (game.done) overlay($("play-overlay"), endLabel(game), "");
  else if (frame.paused)
    overlay($("play-overlay"), game.steps ? "Paused" : "Ready", "");
  else if (frame.countdown)
    overlay($("play-overlay"), String(frame.countdown), "", true);
  else overlay($("play-overlay"), "", "");
}

const gameChannel = new Channel("/ws/game", {
  message: gameMessage,
  ready: configure,
  connection: (ready) => connection("game", ready),
});
const directionKeys = {
  ArrowRight: 0,
  d: 0,
  D: 0,
  ArrowDown: 1,
  s: 1,
  S: 1,
  ArrowLeft: 2,
  a: 2,
  A: 2,
  ArrowUp: 3,
  w: 3,
  W: 3,
};
document.addEventListener("keydown", (event) => {
  if (
    view !== "play" ||
    [
      "INPUT",
      "SELECT",
      "TEXTAREA",
      "BUTTON",
      "WA-BUTTON",
      "WA-SWITCH",
      "WA-DETAILS",
      "WA-SELECT",
      "WA-INPUT",
      "WA-SLIDER",
    ].includes(event.target.tagName)
  )
    return;
  if (event.key in directionKeys && mode === "manual") {
    event.preventDefault();
    if (!event.repeat)
      send({ type: "turn", direction: directionKeys[event.key] });
  } else if (event.code === "Space" && gameFrame && !gameFrame.game.done) {
    event.preventDefault();
    if (!event.repeat) pause(!gameFrame.paused);
  } else if (event.key.toLowerCase() === "r" && !event.repeat) startGame();
});
function autoPause() {
  if (gameFrame && !gameFrame.paused && !gameFrame.game.done) pause(true);
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) autoPause();
});
window.addEventListener("blur", autoPause);
let touchStart;
$("play-stage").addEventListener("pointerdown", (event) => {
  $("play-canvas").focus({ preventScroll: true });
  touchStart = [event.clientX, event.clientY];
  $("play-stage").setPointerCapture(event.pointerId);
});
$("play-stage").addEventListener("pointerup", (event) => {
  if (!touchStart || mode !== "manual") return;
  const dx = event.clientX - touchStart[0],
    dy = event.clientY - touchStart[1];
  touchStart = null;
  if (Math.max(Math.abs(dx), Math.abs(dy)) < 15) return;
  send({
    type: "turn",
    direction: Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 0 : 2) : dy > 0 ? 1 : 3,
  });
});

async function options(select, items, placeholder) {
  // Keep open menus and keyboard selection stable during metadata polling.
  const signature = JSON.stringify([items, placeholder]);
  if (select.dataset.options === signature) return;
  const previous = select.value;
  const entries = placeholder
    ? [{ value: "", label: placeholder }, ...items]
    : items;
  const children = entries.map((item) => {
    const option = document.createElement("wa-option");
    option.value = item.value;
    option.textContent = item.label;
    return option;
  });
  select.replaceChildren(...children);
  await Promise.all(children.map((option) => option.updateComplete));
  select.value = entries.some((item) => item.value === previous)
    ? previous
    : entries[0]?.value || "";
  await select.updateComplete;
  select.dataset.options = signature;
}
async function refreshRuns() {
  const { items } = await api("/api/runs");
  savedRuns = new Map(items.map((item) => [item.id, item]));
  $("history-run").title = $("policy-run").title =
    "Run time (UTC) and board size";
  const runOptions = items.map((item) => ({
    value: item.id,
    label: `${item.id.slice(4, 6)}/${item.id.slice(6, 8)} ${item.id.slice(9, 11)}:${item.id.slice(11, 13)} · ${item.config.board_size}×${item.config.board_size}`,
    // The timestamp in a run ID is UTC.
  }));
  await options($("history-run"), runOptions, "New run");
  await options($("policy-run"), runOptions, items.length ? null : "No runs");
  if (selectedRun) $("history-run").value = selectedRun;
  await refreshPolicies();
  return items;
}
async function refreshPolicies() {
  const runId = $("policy-run").value;
  if (!runId) {
    await options($("policy-checkpoint"), [], "No checkpoints");
    return;
  }
  const { items } = await api(
    `/api/runs/${encodeURIComponent(runId)}/checkpoints`,
  );
  const previous = $("policy-checkpoint").value;
  await options(
    $("policy-checkpoint"),
    items.map((item) => ({
      value: item.name,
      label: `${number(item.step)} steps · ${decimal(item.evaluation.mean_score)}`,
    })),
    items.length ? null : "Saving checkpoint…",
  );
  if (!previous && items.length)
    $("policy-checkpoint").value = items.at(-1).name;
}
$("policy-run").addEventListener("change", () =>
  guarded(async () => {
    $("policy-checkpoint").value = "";
    await refreshPolicies();
    configure();
  }),
);
$("policy-checkpoint").addEventListener("change", configure);

function metrics(row) {
  $("metric-steps").textContent = number(row.step);
  $("metric-progress").textContent = row.total_steps
    ? `/ ${number(row.total_steps)}`
    : "/ 0";
  $("training-progress").style.width =
    `${row.total_steps ? Math.min(100, (row.step / row.total_steps) * 100) : 0}%`;
  $("metric-score").textContent = row.episodes ? decimal(row.mean_score) : "—";
  $("metric-eval").textContent = decimal(row.evaluation_score);
  $("metric-epsilon").textContent = `${Math.round((row.epsilon ?? 1) * 100)}%`;
  $("metric-throughput").textContent = row.step
    ? `${number(Math.round(row.steps_per_second))} steps/s`
    : "0 steps/s";
  $("metric-episodes").textContent = number(row.episodes);
  $("metric-best").textContent = number(row.best_score);
  $("metric-q").textContent = decimal(row.mean_q);
  $("metric-updates").textContent = number(row.updates);
}
function statusLabel(row) {
  $("train-status").textContent =
    {
      idle: "Idle",
      starting: "Starting",
      running: "Running",
      evaluating: "Evaluating",
      stopping: "Stopping",
      stopped: "Stopped",
      completed: "Completed",
      interrupted: "Interrupted",
      failed: "Failed",
    }[row.status] || row.status;
  $("train-status").classList.toggle("active", activeStatuses.has(row.status));
}
function runState(row) {
  liveStatus = row;
  const running = activeStatuses.has(row.status);
  if (!selectedRun || selectedRun === row.run_id) statusLabel(row);
  $("start-training").disabled = running;
  $("stop-training").disabled = !running;
  $("train-form")
    .querySelectorAll("wa-input, wa-select, wa-switch:not(#train-render)")
    .forEach((input) => {
      input.disabled = running;
    });
  if (running && row.render !== undefined)
    $("train-render").checked = row.render;
  $("run-detail").textContent = row.error || "";
  document.querySelector(".sample-panel").hidden =
    !row.run_id || selectedRun !== row.run_id;
  if (selectedRun === row.run_id || (!selectedRun && row.run_id)) {
    if (!selectedRun) guarded(() => selectHistory(row.run_id));
    metrics(row);
    charts?.append(row);
    trainingRenderer.setEnabled(row.render !== false);
    $("live-badge").textContent =
      running && row.render ? "Live" : row.render ? "Last frame" : "Off";
    if (row.render === false) overlay($("train-overlay"), "Rendering off", "");
    else if (row.status === "starting")
      overlay($("train-overlay"), "Starting", "");
  }
}
async function selectHistory(runId) {
  const generation = ++historyGeneration;
  selectedRun = runId;
  document.querySelector(".sample-panel").hidden =
    !runId || runId !== liveStatus.run_id;
  $("history-run").value = runId;
  charts?.reset();
  overlay($("train-overlay"), runId ? "Loading" : "Idle", "");
  if (!runId) {
    metrics({});
    renderCheckpoints([]);
    statusLabel(liveStatus);
    $("saved-config").textContent = "";
    return;
  }
  const [history, policies] = await Promise.all([
    api(`/api/runs/${encodeURIComponent(runId)}/history`),
    api(`/api/runs/${encodeURIComponent(runId)}/checkpoints`),
  ]);
  if (generation !== historyGeneration) return;
  charts?.reset(history.items);
  charts?.policies(policies.items);
  if (history.items.length) {
    metrics(history.items.at(-1));
    statusLabel(savedRuns.get(runId)?.status || history.items.at(-1));
  }
  const config = savedRuns.get(runId)?.config;
  $("saved-config").textContent = config
    ? `${config.board_size} × ${config.board_size} · seed ${config.seed} · learning rate ${config.learning_rate} · γ ${config.gamma} · Double DQN ${config.double_dqn ? "on" : "off"} · shaping ${config.shaping ? "on" : "off"}`
    : "";
  if (runId !== liveStatus.run_id) {
    trainingRenderer.setEnabled(false);
    $("live-badge").textContent = "History";
    overlay($("train-overlay"), "No live stream", "");
  }
  renderCheckpoints(policies.items);
}
$("history-run").addEventListener("change", () =>
  guarded(() => selectHistory($("history-run").value)),
);

function renderCheckpoints(items) {
  $("checkpoint-list").replaceChildren();
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No checkpoints";
    $("checkpoint-list").append(empty);
    return;
  }
  for (const item of items.toReversed()) {
    const row = document.createElement("div");
    row.className = "checkpoint-row";
    const description = document.createElement("div");
    description.className = "checkpoint-step";
    description.append(document.createTextNode(`${number(item.step)} steps`));
    const small = document.createElement("small");
    small.textContent = `Eval ${decimal(item.evaluation.mean_score)}`;
    description.append(small);
    const watch = document.createElement("wa-button");
    watch.setAttribute("appearance", "outlined");
    watch.setAttribute("size", "s");
    watch.textContent = "Load";
    watch.addEventListener("click", () =>
      guarded(async () => {
        $("policy-run").value = selectedRun;
        await refreshPolicies();
        $("policy-checkpoint").value = item.name;
        switchView("play");
        setMode("checkpoint");
        startGame();
      }),
    );
    const download = document.createElement("a");
    download.textContent = ".pt";
    download.setAttribute(
      "aria-label",
      `Download checkpoint at step ${number(item.step)}`,
    );
    download.href = `/api/runs/${encodeURIComponent(selectedRun)}/checkpoints/${encodeURIComponent(item.name)}`;
    row.append(description, download, watch);
    $("checkpoint-list").append(row);
  }
}

const trainingChannel = new Channel("/ws/train", {
  connection: (ready) => connection("train", ready),
  message: (message) => {
    if (message.type === "metrics") runState(message.metrics);
    if (
      message.type === "training_frame" &&
      message.run_id === selectedRun &&
      $("train-render").checked
    ) {
      trainingRenderer.feed(
        {
          game: message.game,
          sequence: message.step,
          generation: `${message.run_id}:${message.episode}`,
          tick_ms: 0,
        },
        true,
      );
      overlay($("train-overlay"), "", "");
    }
  },
});
$("train-form").addEventListener("wa-invalid", (event) => {
  const parameters = document.querySelector(".parameters");
  if (parameters.contains(event.target)) parameters.open = true;
});
$("train-form").addEventListener("submit", (event) => {
  event.preventDefault();
  $("start-training").disabled = true;
  guarded(async () => {
    try {
      const result = await api("/api/train/start", {
        board_size: Number($("train-size").value),
        total_steps: Number($("train-steps").value),
        learning_rate: Number($("train-lr").value),
        seed: Number($("train-seed").value),
        gamma: Number($("train-gamma").value),
        batch_size: Number($("train-batch").value),
        replay_capacity: Number($("train-capacity").value),
        checkpoint_every: Number($("train-checkpoint").value),
        double_dqn: $("train-double").checked,
        shaping: $("train-shaping").checked,
        render: $("train-render").checked,
      });
      selectedRun = result.run_id;
      runState({ ...result, step: 0 });
      await refreshRuns();
      await selectHistory(result.run_id);
    } finally {
      $("start-training").disabled = activeStatuses.has(liveStatus.status);
    }
  });
});
$("stop-training").addEventListener("click", () =>
  guarded(async () => {
    $("stop-training").disabled = true;
    $("stop-training").textContent = "Stopping…";
    try {
      runState(await api("/api/train/stop", {}));
      await refreshExperiment();
    } finally {
      $("stop-training").textContent = "Stop";
    }
  }),
);
$("train-render").addEventListener("change", () =>
  guarded(async () => {
    trainingRenderer.setEnabled($("train-render").checked);
    if (activeStatuses.has(liveStatus.status))
      await api("/api/train/render", { enabled: $("train-render").checked });
    if (!$("train-render").checked)
      overlay($("train-overlay"), "Rendering off", "");
  }),
);
async function refreshExperiment() {
  await refreshRuns();
  if (!selectedRun) return;
  const { items } = await api(
    `/api/runs/${encodeURIComponent(selectedRun)}/checkpoints`,
  );
  charts?.policies(items);
  renderCheckpoints(items);
}
guarded(async () => {
  const runs = await refreshRuns();
  if (runs.length && !selectedRun) await selectHistory(runs[0].id);
  runState(await api("/api/train/status"));
});
// Only checkpoint metadata is polled. Frames and metrics arrive over WebSockets.
const refreshTimer = setInterval(() => {
  if (!document.hidden) guarded(refreshExperiment);
}, 5000);
window.addEventListener("pagehide", () => {
  clearInterval(refreshTimer);
  gameChannel.close();
  trainingChannel.close();
  playRenderer.destroy();
  trainingRenderer.destroy();
  charts?.destroy();
});
