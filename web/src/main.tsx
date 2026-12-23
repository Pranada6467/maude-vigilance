/// <reference types="vite/client" />
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { Stories } from "./Stories";

const params = new URLSearchParams(location.search);
const workbench = ["workbench", "device", "k", "q", "as_of", "compare", "invite", "invite_code"]
  .some(key => params.has(key));
const styles = workbench ? import("./styles.css") : import("./stories.css");

const rootEl = document.getElementById("root");
if (rootEl) {
  void styles.then(() => createRoot(rootEl).render(
    <StrictMode>
      {workbench ? <App /> : <Stories />}
    </StrictMode>
  ));
}
