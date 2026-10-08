// Chart.js configuration lives here. The trainer only emits numeric observations.
import { color } from "./theme.js";
function chartPalette() {
  return {
    green: color("accent"),
    teal: color("evaluation"),
    clay: color("danger"),
    grid: color("border"),
    text: color("muted"),
    surface: color("popover"),
    ink: color("text"),
  };
}
let palette = chartPalette();
const line = (label, color, extra = {}) => ({
  label,
  data: [],
  borderColor: color,
  backgroundColor: color,
  borderWidth: 1.5,
  pointRadius: 0,
  pointHoverRadius: 4,
  tension: 0,
  ...extra,
});

function makeChart(id, datasets, secondary = false) {
  window.Chart.defaults.font.family = "Geist Mono, monospace";
  return new window.Chart(document.getElementById(id), {
    type: "line",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      interaction: { mode: "nearest", intersect: false },
      plugins: {
        legend: {
          display: id !== "score-chart",
          position: "bottom",
          labels: {
            usePointStyle: true,
            pointStyle: "line",
            boxWidth: 18,
            color: palette.text,
            font: { size: 10 },
          },
        },
        tooltip: {
          backgroundColor: palette.surface,
          titleColor: palette.ink,
          bodyColor: palette.ink,
          padding: 10,
          titleFont: { size: 10 },
          bodyFont: { size: 10 },
          callbacks: {
            title: (items) =>
              `Step ${Number(items[0].parsed.x).toLocaleString()}`,
          },
        },
      },
      scales: {
        x: {
          type: "linear",
          grid: { display: false },
          border: { display: false },
          ticks: {
            maxTicksLimit: 5,
            color: palette.text,
            font: { size: 10 },
            callback: (value) => (value >= 1000 ? `${value / 1000}k` : value),
          },
        },
        y: {
          beginAtZero: true,
          grid: { color: palette.grid },
          border: { display: false },
          ticks: { maxTicksLimit: 5, color: palette.text, font: { size: 10 } },
        },
        ...(secondary
          ? {
              right: {
                position: "right",
                beginAtZero: true,
                grid: { display: false },
                border: { display: false },
                ticks: {
                  maxTicksLimit: 4,
                  color: palette.text,
                  font: { size: 10 },
                },
              },
            }
          : {}),
      },
    },
  });
}

export class TrainingCharts {
  constructor() {
    if (!window.Chart)
      throw new Error(
        "Chart.js did not load. Run ./run.sh setup, then reload.",
      );
    this.score = makeChart("score-chart", [
      line("Training", palette.green),
      line("Evaluation", palette.teal, { pointRadius: 3 }),
    ]);
    this.loss = makeChart("loss-chart", [
      line("Huber loss", palette.clay),
      line("TD error", palette.green),
    ]);
    this.behavior = makeChart(
      "behavior-chart",
      [
        line("Exploration ε", palette.teal),
        line("Episode length", palette.green, { yAxisID: "right" }),
      ],
      true,
    );
    this.rows = new Map();
    this.checkpoints = [];
    this.appearanceHandler = () => this.applyTheme();
    window.addEventListener("appearancechange", this.appearanceHandler);
  }
  applyTheme() {
    palette = chartPalette();
    for (const [chart, colors] of [
      [this.score, [palette.green, palette.teal]],
      [this.loss, [palette.clay, palette.green]],
      [this.behavior, [palette.teal, palette.green]],
    ]) {
      chart.data.datasets.forEach((dataset, i) => {
        dataset.borderColor = dataset.backgroundColor = colors[i];
      });
      chart.options.plugins.legend.labels.color = palette.text;
      Object.assign(chart.options.plugins.tooltip, {
        backgroundColor: palette.surface,
        titleColor: palette.ink,
        bodyColor: palette.ink,
      });
      for (const scale of Object.values(chart.options.scales)) {
        scale.ticks.color = palette.text;
        if (scale.grid.display !== false) scale.grid.color = palette.grid;
      }
      chart.update("none");
    }
  }
  destroy() {
    window.removeEventListener("appearancechange", this.appearanceHandler);
    for (const chart of [this.score, this.loss, this.behavior]) chart.destroy();
  }
  reset(rows = []) {
    this.rows = new Map(
      rows
        .filter((row) => row.step !== undefined)
        .map((row) => [row.step, row]),
    );
    this.checkpoints = [];
    this.draw();
  }
  append(row) {
    if (row.step !== undefined) this.rows.set(row.step, row);
    this.draw();
  }
  policies(items) {
    this.checkpoints = items;
    this.draw();
  }
  draw() {
    const rows = [...this.rows.values()].sort((a, b) => a.step - b.step);
    const stride = Math.max(1, Math.ceil(rows.length / 1500));
    const sampled = rows.filter(
      (_, i) => i % stride === 0 || i === rows.length - 1,
    );
    const points = (key) =>
      sampled
        .filter((row) => row[key] !== null && row[key] !== undefined)
        .map((row) => ({ x: row.step, y: row[key] }));
    this.score.data.datasets[0].data = points("mean_score");
    this.score.data.datasets[1].data = this.checkpoints
      .filter((item) => item.evaluation.mean_score !== null)
      .map((item) => ({ x: item.step, y: item.evaluation.mean_score }));
    this.loss.data.datasets[0].data = points("loss");
    this.loss.data.datasets[1].data = points("td_error");
    this.behavior.data.datasets[0].data = points("epsilon");
    this.behavior.data.datasets[1].data = points("mean_length");
    for (const chart of [this.score, this.loss, this.behavior])
      chart.update("none");
    document.getElementById("empty-chart").hidden = rows.some(
      (row) => row.step > 0,
    );
  }
}
