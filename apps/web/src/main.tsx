import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";
import { preparedSample } from "./lib/preparedSample";
import "./styles.css";

const root = document.getElementById("root");

if (!root) {
  throw new Error("Application root is missing");
}

createRoot(root).render(
  <StrictMode>
    <App preparedSample={import.meta.env.MODE === "standalone" ? preparedSample : undefined} />
  </StrictMode>,
);
