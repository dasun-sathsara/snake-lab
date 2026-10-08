// Browser/network details live here so app.js can talk in game commands.
export async function api(path, body) {
  const response = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const result = await response.json();
  if (!response.ok) {
    const detail = result.detail;
    throw new Error(
      Array.isArray(detail)
        ? detail.map((item) => item.msg).join("; ")
        : detail || "Request failed",
    );
  }
  return result;
}

export class Channel {
  constructor(path, { message, ready = () => {}, connection = () => {} }) {
    this.path = path;
    this.handlers = { message, ready, connection };
    this.retry = 500;
    this.connect();
  }
  connect() {
    this.socket = new WebSocket(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${this.path}`,
    );
    this.socket.onopen = () => {
      this.retry = 500;
      this.handlers.connection(true);
      this.handlers.ready();
    };
    this.socket.onmessage = (event) =>
      this.handlers.message(JSON.parse(event.data));
    this.socket.onclose = () => {
      this.handlers.connection(false);
      if (!this.closed) {
        setTimeout(() => this.connect(), this.retry);
        this.retry = Math.min(this.retry * 2, 10_000);
      }
    };
    this.socket.onerror = () => this.socket.close();
  }
  send(command) {
    if (this.socket.readyState !== WebSocket.OPEN)
      throw new Error("The game is reconnecting. Try again once connected.");
    this.socket.send(JSON.stringify(command));
  }
  close() {
    this.closed = true;
    this.socket.close();
  }
}
