import styles from "./styles.css?raw";
import { describe, expect, it } from "vitest";

describe("responsive accessibility style contract", () => {
  it("removes non-essential motion when reduced motion is requested", () => {
    expect(styles).toContain("@media (prefers-reduced-motion: reduce)");
    expect(styles).toMatch(/scroll-behavior:\s*auto\s*!important/);
    expect(styles).toMatch(/transition-duration:\s*0\.01ms\s*!important/);
    expect(styles).toMatch(/animation-duration:\s*0\.01ms\s*!important/);
    expect(styles).toMatch(/animation-iteration-count:\s*1\s*!important/);
  });

  it("collapses multi-column content at narrow viewport widths", () => {
    expect(styles).toContain("@media (max-width: 880px)");
    expect(styles).toMatch(
      /@media \(max-width: 880px\)[\s\S]*?\.hero,[\s\S]*?\.workspace-grid\s*{[\s\S]*?grid-template-columns:\s*1fr/,
    );
    expect(styles).toContain("@media (max-width: 560px)");
    expect(styles).toMatch(/min-width:\s*320px/);
  });

  it("keeps focus and state boundaries visible in forced-colors mode", () => {
    expect(styles).toContain("@media (forced-colors: active)");
    expect(styles).toMatch(/outline:\s*3px solid/);
    expect(styles).toMatch(
      /@media \(forced-colors: active\)[\s\S]*?border:\s*2px solid CanvasText/,
    );
  });
});
