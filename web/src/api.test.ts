import { afterEach, expect, it, vi } from "vitest";
import { fetchHealth } from "./api";

afterEach(() => vi.unstubAllGlobals());

it.each([
  ["Bad date", "Bad date"],
  [[{ loc: ["body", "query_text"], msg: "Too long" }], "query_text: Too long"],
])("shows a readable server error", async (detail, shown) => {
  vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ detail }), { status: 422 }));
  await expect(fetchHealth()).rejects.toThrow(shown);
});
