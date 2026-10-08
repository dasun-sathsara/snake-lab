// Appearance is a presentation concern. The engine and observations do not change.
const root = document.documentElement;
let appearance = "dark";
try {
  if (localStorage.getItem("snake-lab-appearance") === "light")
    appearance = "light";
} catch {
  /* The preference still works when browser storage is unavailable. */
}

function apply(next) {
  appearance = next;
  root.dataset.appearance = next;
  root.classList.toggle("wa-dark", next === "dark");
  root.classList.toggle("wa-light", next === "light");
  const button = document.getElementById("appearance-toggle");
  button.textContent = next === "dark" ? "Light" : "Dark";
  button.setAttribute(
    "title",
    `Switch to ${next === "dark" ? "light" : "dark"} mode`,
  );
  document.querySelector('meta[name="theme-color"]').content = color("page");
  window.dispatchEvent(new CustomEvent("appearancechange"));
}
export function color(name) {
  return getComputedStyle(root).getPropertyValue(`--${name}`).trim();
}
apply(appearance);
document.getElementById("appearance-toggle").addEventListener("click", () => {
  const next = appearance === "dark" ? "light" : "dark";
  try {
    localStorage.setItem("snake-lab-appearance", next);
  } catch {
    /* Optional persistence. */
  }
  apply(next);
});
