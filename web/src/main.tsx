import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

// Keep each page's global stylesheet with its component. Standalone dynamic
// CSS imports can collapse into a single preloaded stylesheet in production.
async function loadPage() {
  const params = new URLSearchParams(location.search);
  const workbench = ["workbench", "device", "k", "q", "as_of", "compare", "invite", "invite_code"]
    .some(key => params.has(key));
  if (workbench) return (await import("./App")).App;
  return (await import("./Stories")).Stories;
}

const rootEl = document.getElementById("root");
if (rootEl) {
  const root = createRoot(rootEl);
  void loadPage().then(Page => root.render(<StrictMode><Page /></StrictMode>));
}
