// Talks to the FastAPI backend on the same origin. The login cookie is HttpOnly, so it never shows up here.

export type Category = { id: string; label: string };

export type Session = {
  authenticated: boolean;
  auth_enabled: boolean;
  categories: Category[];
  examples: string[];
  pages: number | null;
  chunks: number | null;
};

export type Source = {
  number: number;
  title: string;
  url: string;
  heading_path: string | null;
  category: string;
  score: number | null;
};

export type Filters = {
  categories: string[] | null;
  include_ua: boolean;
  include_homebrew: boolean;
};

export type Done = {
  query_id: string;
  cited: number[];
  cached: boolean;
  limited: boolean;
  latency_ms: number;
};

export class ApiError extends Error {
  status: number;
  retryAfter: number | null;

  constructor(status: number, message: string, retryAfter: number | null = null) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function fail(r: Response): Promise<never> {
  let message = r.statusText || "Request failed";
  try {
    const body = await r.json();
    if (typeof body.detail === "string") message = body.detail;
  } catch {
    // not JSON
  }
  const retry = r.headers.get("Retry-After");
  throw new ApiError(r.status, message, retry ? Number(retry) : null);
}

function post(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  return fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    credentials: "same-origin",
    signal,
  });
}

export async function getSession(): Promise<Session> {
  const r = await fetch("/session", { credentials: "same-origin" });
  if (!r.ok) await fail(r);
  return r.json();
}

export async function login(password: string): Promise<void> {
  const r = await post("/login", { password });
  if (!r.ok) await fail(r);
}

export async function logout(): Promise<void> {
  await post("/logout", {});
}

export async function sendFeedback(queryId: string, value: 1 | -1): Promise<void> {
  const r = await post("/feedback", { query_id: queryId, value });
  if (!r.ok) await fail(r);
}

export type StreamHandlers = {
  onSources: (sources: Source[]) => void;
  onToken: (text: string) => void;
  onDone: (done: Done) => void;
  onError: (message: string) => void;
};

/** POST /ask/stream and feed Server-Sent Events to the handlers. Throws ApiError for HTTP errors. */
export async function streamAnswer(
  question: string,
  filters: Filters,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const r = await post("/ask/stream", { question, filters }, signal);
  if (!r.ok || !r.body) await fail(r);

  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (event === "sources") handlers.onSources(payload.sources);
      else if (event === "token") handlers.onToken(payload.text);
      else if (event === "done") handlers.onDone(payload);
      else if (event === "error") handlers.onError(payload.message);
    }
  }
}
