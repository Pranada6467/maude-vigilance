// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { TimelineChart } from "./TimelineChart";
import type { TimelineBucket } from "../types";

afterEach(cleanup);

const timeline: TimelineBucket[] = [
  { period: "2020-01", count: 3, event_types: { Malfunction: 3 } },
  { period: "2020-02", count: 0, event_types: {} },
  { period: "2020-03", count: 1, event_types: { Injury: 1 } },
];

it("keeps its months reachable and shows an empty month as zero", () => {
  const { container } = render(<TimelineChart timeline={timeline} recalls={[]} />);
  // An element with role="img" hides everything inside it from screen readers.
  expect(container.querySelector('[role="img"] [role="button"]')).toBeNull();
  fireEvent.focus(screen.getByRole("button", { name: "2020-02, 0 reports" }));
  expect(container.querySelector(".chart-tooltip")!.textContent).toContain("2020-02 · 0 reports");
  expect(screen.getByRole("button", { name: "2020-03, 1 report" })).toBeTruthy();
});

it("spaces its month labels evenly and always labels the last month", () => {
  const months = Array.from({ length: 20 }, (_, i) => ({
    period: `${2020 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`,
    count: 1,
    event_types: { Injury: 1 },
  }));
  const { container } = render(<TimelineChart timeline={months} recalls={[]} />);
  const labels = [...container.querySelectorAll("svg text")]
    .map(node => node.textContent ?? "")
    .filter(text => /^\d{4}-\d{2}$/.test(text));
  const positions = labels.map(label => months.findIndex(month => month.period === label));
  expect(positions).toEqual([1, 4, 7, 10, 13, 16, 19]);
});

it("calls the reports a sample unless every report is stored", () => {
  const { container, rerender } = render(<TimelineChart timeline={timeline} recalls={[]} />);
  expect(container.textContent).toContain("The sample favours recalled devices");
  rerender(<TimelineChart timeline={timeline} recalls={[]} complete />);
  expect(container.textContent).not.toContain("sample");
  expect(container.textContent).toContain("are hidden");
});
