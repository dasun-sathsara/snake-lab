// All canvas drawing, interpolation, and decorative effects stay out of the learner.
import { color } from "./theme.js";
const colors = {};
function updatePalette() {
  Object.assign(colors, {
    board: color("board"),
    grid: color("board-grid"),
    boundary: color("board-border"),
    snake: color("snake"),
    head: color("snake-head"),
    tail: color("snake-tail"),
    food: color("food"),
  });
}
updatePalette();
window.addEventListener("appearancechange", updatePalette);
const vectors = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

export class BoardRenderer {
  constructor(canvas) {
    this.enabled = true;
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.particles = [];
    this.previous = null;
    this.received = performance.now();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas.parentElement);
    this.resize();
    this.animate = (now) => {
      this.draw(now);
      this.animation = requestAnimationFrame(this.animate);
    };
    this.animation = requestAnimationFrame(this.animate);
  }
  resize() {
    const width = this.canvas.parentElement.clientWidth;
    if (!width) return;
    const ratio = Math.min(devicePixelRatio || 1, 3);
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(width * ratio);
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.width = width;
  }
  feed(frame, snap = false) {
    const old = this.frame;
    const changed =
      !old ||
      old.generation !== frame.generation ||
      old.game.steps !== frame.game.steps ||
      old.game.done !== frame.game.done;
    if (changed || snap) {
      if (!old || old.generation !== frame.generation) this.particles = [];
      this.transition =
        !snap &&
        old &&
        old.generation === frame.generation &&
        frame.game.steps === old.game.steps + 1 &&
        !frame.game.done;
      this.previous = this.transition ? old.game.snake : frame.game.snake;
      this.duration = frame.tick_ms || 120;
      this.received = performance.now();
      if (
        !snap &&
        old?.game.food &&
        old.generation === frame.generation &&
        frame.game.score > old.game.score &&
        !reducedMotion.matches
      ) {
        const [x, y] = old.game.food;
        this.particles = Array.from({ length: 10 }, (_, i) => ({
          x,
          y,
          angle: (i * Math.PI) / 5,
          born: this.received,
        }));
      }
      if (frame.game.done && !old?.game.done) {
        this.canvas.parentElement.classList.remove("dead");
        void this.canvas.parentElement.offsetWidth;
        this.canvas.parentElement.classList.add("dead");
      }
    }
    this.frame = frame;
  }
  draw(now) {
    if (
      !this.enabled ||
      !this.width ||
      this.canvas.offsetParent === null ||
      document.hidden
    )
      return;
    const ctx = this.context,
      width = this.width;
    ctx.clearRect(0, 0, width, width);
    ctx.fillStyle = colors.board;
    ctx.fillRect(0, 0, width, width);
    const game = this.frame?.game;
    const n = game?.size || 20;
    const margin = width * 0.035,
      cell = (width - 2 * margin) / n;
    const center = ([x, y]) => [
      margin + (x + 0.5) * cell,
      margin + (y + 0.5) * cell,
    ];
    ctx.strokeStyle = colors.grid;
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const p = margin + cell * i;
      ctx.moveTo(p, margin);
      ctx.lineTo(p, width - margin);
      ctx.moveTo(margin, p);
      ctx.lineTo(width - margin, p);
    }
    ctx.stroke();
    // The playable boundary is the grid edge, inside the canvas padding.
    ctx.strokeStyle = colors.boundary;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(margin, margin, width - 2 * margin, width - 2 * margin);
    if (!game) return;
    if (game.food) {
      const [x, y] = center(game.food);
      const pulse = reducedMotion.matches ? 1 : 1 + 0.07 * Math.sin(now / 300);
      ctx.fillStyle = colors.food + "13";
      ctx.beginPath();
      ctx.arc(x, y, cell * 0.65, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = colors.food;
      ctx.beginPath();
      ctx.arc(x, y, cell * 0.27 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffe0b9";
      ctx.beginPath();
      ctx.arc(x - cell * 0.07, y - cell * 0.07, cell * 0.07, 0, Math.PI * 2);
      ctx.fill();
    }
    const progress = reducedMotion.matches
      ? 1
      : Math.min(1, (now - this.received) / this.duration);
    // A body is one path, not a set of independently sliding cells. Preserve
    // every grid corner, then advance the head and shorten the tail along it.
    let path = game.snake;
    const moving = this.transition;
    if (moving) {
      const growing = game.snake.length > this.previous.length;
      if (!growing) path = [...path, this.previous.at(-1)];
      const head = path[0],
        neck = path[1];
      const start = [
        neck[0] + (head[0] - neck[0]) * progress,
        neck[1] + (head[1] - neck[1]) * progress,
      ];
      const tail = path.at(-1),
        beforeTail = path.at(-2);
      const end = growing
        ? tail
        : [
            tail[0] + (beforeTail[0] - tail[0]) * progress,
            tail[1] + (beforeTail[1] - tail[1]) * progress,
          ];
      path = [start, ...path.slice(1, -1), end];
    }
    const points = path.map(center);
    ctx.lineCap = ctx.lineJoin = "round";
    const gradient = ctx.createLinearGradient(...points.at(-1), ...points[0]);
    gradient.addColorStop(0, colors.tail);
    gradient.addColorStop(1, colors.snake);
    ctx.strokeStyle = game.done ? "#986f66" : gradient;
    ctx.lineWidth = cell * 0.68;
    ctx.beginPath();
    points
      .toReversed()
      .forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    const [hx, hy] = points[0];
    ctx.fillStyle = game.done ? "#efa294" : colors.head;
    ctx.beginPath();
    ctx.arc(hx, hy, cell * 0.37, 0, Math.PI * 2);
    ctx.fill();
    const [dx, dy] = vectors[game.direction];
    for (const sign of [-1, 1]) {
      const ex = hx + dx * cell * 0.14 - dy * sign * cell * 0.15;
      const ey = hy + dy * cell * 0.14 + dx * sign * cell * 0.15;
      ctx.fillStyle = "#f4ffea";
      ctx.beginPath();
      ctx.arc(ex, ey, cell * 0.075, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#22311b";
      ctx.beginPath();
      ctx.arc(
        ex + dx * cell * 0.025,
        ey + dy * cell * 0.025,
        cell * 0.038,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }
    this.particles = this.particles.filter((p) => now - p.born < 450);
    for (const particle of this.particles) {
      const t = (now - particle.born) / 450;
      const [x, y] = center([particle.x, particle.y]);
      ctx.globalAlpha = 1 - t;
      ctx.fillStyle = colors.food;
      ctx.beginPath();
      ctx.arc(
        x + Math.cos(particle.angle) * cell * t * 1.7,
        y + Math.sin(particle.angle) * cell * t * 1.7,
        cell * 0.06,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
  destroy() {
    cancelAnimationFrame(this.animation);
    this.observer.disconnect();
  }
  setEnabled(enabled) {
    this.enabled = enabled;
  }
}

export class ChannelInspector {
  constructor(container) {
    this.canvases = [
      "Walls",
      "Head",
      "Body order",
      "Food",
      "Heading x",
      "Heading y",
      "Hunger",
    ].map((name) => {
      const item = document.createElement("div");
      item.className = "channel-item";
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 110;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `${name} observation channel`);
      const label = document.createElement("span");
      label.textContent = name;
      item.append(canvas, label);
      container.append(item);
      return canvas;
    });
  }
  feed(game) {
    const side = game.size + 2,
      cell = 110 / side;
    const [dx, dy] = vectors[game.direction];
    const body = new Map(
      game.snake.map(([x, y], i) => [`${x},${y}`, (i + 1) / game.size ** 2]),
    );
    const head = game.snake[0];
    this.canvases.forEach((canvas, channel) => {
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = colors.board;
      ctx.fillRect(0, 0, 110, 110);
      for (let y = 0; y < side; y++)
        for (let x = 0; x < side; x++) {
          const wall = x === 0 || y === 0 || x === side - 1 || y === side - 1;
          const gx = x - 1,
            gy = y - 1;
          const value = [
            wall ? 1 : 0,
            gx === head[0] && gy === head[1] ? 1 : 0,
            body.get(`${gx},${gy}`) || 0,
            game.food && gx === game.food[0] && gy === game.food[1] ? 1 : 0,
            wall ? 0 : dx,
            wall ? 0 : dy,
            wall ? 0 : Math.min(1, game.steps_without_food / game.hunger_limit),
          ][channel];
          if (!value) continue;
          ctx.fillStyle =
            channel === 3 ? colors.food : value < 0 ? "#9aa9e2" : colors.snake;
          // Display gain makes short bodies visible; the actual inputs remain normalized.
          ctx.globalAlpha =
            channel === 2
              ? 0.35 + 0.65 * Math.min(1, value * 10)
              : Math.max(0.15, Math.abs(value));
          ctx.fillRect(x * cell, y * cell, cell + 0.2, cell + 0.2);
        }
      ctx.globalAlpha = 1;
    });
  }
}
