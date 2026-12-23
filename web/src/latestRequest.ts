import { useEffect, useState } from "react";

export interface RequestTicket {
  signal: AbortSignal;
  /** True until a newer request begins or the slot is cancelled. Check before every state commit. */
  isLatest: () => boolean;
}

/**
 * Lets only the most recent request commit. Starting a request aborts the one before it, and the
 * monotonic ID also rejects a response that had already arrived when the abort fired.
 */
export class LatestRequest {
  private latestReqId = 0;
  private controller: AbortController | null = null;

  begin(): RequestTicket {
    this.cancel();
    const reqId = this.latestReqId;
    const controller = new AbortController();
    this.controller = controller;
    return { signal: controller.signal, isLatest: () => reqId === this.latestReqId };
  }

  cancel(): void {
    this.latestReqId += 1;
    this.controller?.abort();
    this.controller = null;
  }
}

/** A `LatestRequest` that lives as long as the component and is cancelled on unmount. */
export function useLatestRequest(): LatestRequest {
  const [requests] = useState(() => new LatestRequest());
  useEffect(() => () => requests.cancel(), [requests]);
  return requests;
}
