// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Stories } from "./Stories";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("keeps labels optional and resets the reveal and filters on device changes", () => {
  vi.stubGlobal("requestAnimationFrame", () => 1);
  const { container } = render(<Stories />);
  expect(container.querySelector(".empty-month")?.textContent).toMatch(/^2020-06 to .*no reports in sample/);
  expect(container.querySelector(".empty-month svg")).toBeNull();
  expect(screen.getByText("Apr 2020")).toBeTruthy();
  fireEvent.click(screen.getByText("Feature labels"));
  expect(container.querySelector("main.simple")).toBeTruthy();
  const cases = [
    ["Infusion pump", 200, "Alarm · 77", "10019735", "Z-1271-2022"],
    ["Ventilator", 215, "Foam · 15", "12954976", "Z-0882-2023"],
    ["X-ray system", 62, "Collision · 2", "9488505", "Z-0108-2021"],
  ] as const;
  for (const [kind, count, filter, id, recall] of cases) {
    fireEvent.click(screen.getByText(kind));
    expect(container.querySelectorAll("#plot circle")).toHaveLength(count);
    expect(screen.getByText(filter).getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("#report")?.textContent).toContain(id);
    expect(container.querySelector("#later")).toBeNull();
    fireEvent.click(screen.getByText(/Next report/));
    expect(container.querySelector("#report")?.textContent).not.toContain(id);
    fireEvent.click(container.querySelector('#plot circle[fill="#d6e0eb"]')!);
    expect(screen.getByText(/All ·/).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByText(/What happened next/));
    expect(container.querySelector("#later")?.textContent).toContain(recall);
  }
});

it("opens reports from the keyboard, with the dots as one tab stop", () => {
  const { container } = render(<Stories />);
  const stops = () => [...container.querySelectorAll('#plot [tabindex="0"]')];
  const matches = [...container.querySelectorAll('#plot circle[fill="#2368c9"]')];
  const press = (key: string) => fireEvent.keyDown(document.activeElement!, { key });
  const shown = () => container.querySelector("#report")!.textContent;
  expect(stops()).toHaveLength(1);
  (stops()[0] as SVGElement).focus();
  press("Home");
  for (const [key, at] of [["ArrowRight", 1], ["ArrowDown", 2], ["ArrowLeft", 1], ["ArrowUp", 0],
    ["ArrowLeft", 0], ["End", 76], ["ArrowRight", 76]] as const) {
    press(key);
    expect(document.activeElement).toBe(matches[at]);
    expect(stops()).toEqual([matches[at]]);
    expect(shown()).toContain(matches[at].getAttribute("data-report"));
  }
  expect(screen.getByText("Alarm · 77").getAttribute("aria-pressed")).toBe("true");
});
