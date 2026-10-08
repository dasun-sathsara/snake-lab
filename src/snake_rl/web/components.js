// Locally served, prebundled web components. No frontend build step or CDN.
import "/vendor/webawesome/components/button/button.js";
import "/vendor/webawesome/components/details/details.js";
import "/vendor/webawesome/components/switch/switch.js";
import "/vendor/webawesome/components/select/select.js";
import "/vendor/webawesome/components/slider/slider.js";
import "/vendor/webawesome/components/input/input.js";

// Upgrade controls before the coordinator reads or changes their properties.
await Promise.all(
  [
    "wa-button",
    "wa-details",
    "wa-switch",
    "wa-select",
    "wa-option",
    "wa-slider",
    "wa-input",
  ].map((name) => customElements.whenDefined(name)),
);

// Action state belongs on the focusable native button, not its generic host.
export function setPressed(button, pressed) {
  button.shadowRoot
    .querySelector('[part~="button"]')
    .setAttribute("aria-pressed", pressed);
}
