import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";

import { App } from "./App";
import { preparedSample } from "./lib/preparedSample";
import { SAMPLE_EVIDENCE } from "./lib/sample";

it("reviews the bundled example without a server and resets on a second run", async () => {
  const request = vi.spyOn(globalThis, "fetch");
  const user = userEvent.setup();
  expect(preparedSample.text).toBe(SAMPLE_EVIDENCE.words.map(word => word.surface).join(" "));
  render(<App preparedSample={preparedSample} />);
  const sample = screen.getByRole("button", { name: /check tamil/i });
  expect(screen.getByRole("heading", { name: "One digit can change the meaning." })).toBeVisible();
  await user.click(sample);
  expect(screen.getByRole("heading", { name: /please repeat/i })).toHaveFocus();
  await user.click(screen.getByRole("button", { name: "Confirm dosage" }));
  await user.click(screen.getByRole("button", { name: "Mark transcript reviewed" }));
  await user.click(sample);
  expect(screen.getByRole("button", { name: "Mark transcript reviewed" })).toBeDisabled();
  expect(request).not.toHaveBeenCalled();
});
