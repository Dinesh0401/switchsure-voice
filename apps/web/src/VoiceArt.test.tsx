import { render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";

import { App } from "./App";
import { SAMPLE_EVIDENCE } from "./lib/sample";

it("identifies the prepared sample and offers a keyboard path to typed entry", () => {
  render(<App />);
  const example = within(screen.getByRole("figure"));
  expect(example.getByText("Sample transcript")).toBeVisible();
  expect(example.getByRole("paragraph")).toHaveTextContent(
    SAMPLE_EVIDENCE.words.map((word) => word.surface).join(" "),
  );
  expect(screen.getByRole("link", { name: "Type instead" })).toHaveAttribute("href", "#typed-fallback");
  expect(screen.getByRole("link", { name: "How it works" })).toHaveAttribute("href", "#how-it-works");
});
