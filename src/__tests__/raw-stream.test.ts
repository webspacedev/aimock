import { describe, it, expect, afterEach } from "vitest";
import * as http from "node:http";
import type { Fixture } from "../types.js";
import { createServer, type ServerInstance } from "../server.js";

// --- helpers ---

function request(
  method: string,
  url: string,
  body?: unknown,
): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(url);
    const data = body === undefined ? undefined : JSON.stringify(body);
    const headers: http.OutgoingHttpHeaders = {};
    if (data !== undefined) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = Buffer.byteLength(data);
    }
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: parsed.port,
        path: `${parsed.pathname}${parsed.search}`,
        method,
        headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (c: Buffer) => chunks.push(c));
        res.on("end", () =>
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString(),
          }),
        );
      },
    );
    req.on("error", reject);
    if (data !== undefined) req.write(data);
    req.end();
  });
}

/** Split an SSE body into raw frames preserving the verbatim `data:` payloads. */
function frames(body: string): { event?: string; data: string }[] {
  return body
    .split("\n\n")
    .map((block) => block.trim())
    .filter((block) => block.length > 0)
    .map((block) => {
      const lines = block.split("\n");
      let event: string | undefined;
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event: ")) event = line.slice("event: ".length);
        else if (line.startsWith("data: ")) dataLines.push(line.slice("data: ".length));
      }
      return { event, data: dataLines.join("\n") };
    });
}

let instance: ServerInstance | null = null;

afterEach(async () => {
  if (instance) {
    await new Promise<void>((resolve) => instance!.server.close(() => resolve()));
    instance = null;
  }
});

describe("rawStream fixtures", () => {
  it("emits verbatim named Responses events with no shape coercion or auto-DONE", async () => {
    const fixture: Fixture = {
      match: { userMessage: "raw-responses" },
      response: {
        rawStream: [
          { event: "response.created", data: { type: "response.created", sequence_number: 1 } },
          {
            event: "response.completed",
            data: { type: "response.completed", sequence_number: 2, future_field: "kept" },
          },
        ],
      },
    };
    instance = await createServer([fixture]);
    const res = await request("POST", `${instance.url}/v1/responses`, {
      model: "gpt-5",
      input: [{ role: "user", content: "raw-responses" }],
      stream: true,
    });

    expect(res.status).toBe(200);
    expect(res.headers["content-type"]).toBe("text/event-stream");
    const parsed = frames(res.body);
    expect(parsed.map((f) => f.event)).toEqual(["response.created", "response.completed"]);
    // Verbatim: unknown additive field survives, no `[DONE]` was appended.
    expect(parsed.some((f) => f.data.includes("future_field"))).toBe(true);
    expect(res.body).not.toContain("[DONE]");
  });

  it("emits verbatim chat-completions frames including an explicit [DONE] sentinel", async () => {
    const fixture: Fixture = {
      match: { userMessage: "raw-chat" },
      response: {
        rawStream: [
          { data: { id: "chatcmpl-raw", choices: [{ delta: { content: "Hi" }, index: 0 }] } },
          { data: "[DONE]" },
        ],
      },
    };
    instance = await createServer([fixture]);
    const res = await request("POST", `${instance.url}/v1/chat/completions`, {
      model: "chat-local",
      messages: [{ role: "user", content: "raw-chat" }],
      stream: true,
    });

    expect(res.status).toBe(200);
    expect(res.body).toContain('data: {"id":"chatcmpl-raw"');
    expect(res.body.trimEnd().endsWith("data: [DONE]")).toBe(true);
  });

  it("emits verbatim Anthropic events", async () => {
    const fixture: Fixture = {
      match: { userMessage: "raw-anthropic" },
      response: {
        rawStream: [
          { event: "message_start", data: { type: "message_start" } },
          { event: "message_stop", data: { type: "message_stop" } },
        ],
      },
    };
    instance = await createServer([fixture]);
    const res = await request("POST", `${instance.url}/v1/messages`, {
      model: "claude-sonnet-4-6",
      max_tokens: 16,
      messages: [{ role: "user", content: "raw-anthropic" }],
      stream: true,
    });

    expect(res.status).toBe(200);
    expect(frames(res.body).map((f) => f.event)).toEqual(["message_start", "message_stop"]);
  });

  it("rejects a rawStream fixture on a non-streaming request", async () => {
    const fixture: Fixture = {
      match: { userMessage: "raw-nonstream" },
      response: {
        rawStream: [{ event: "response.completed", data: { type: "response.completed" } }],
      },
    };
    instance = await createServer([fixture]);
    const res = await request("POST", `${instance.url}/v1/responses`, {
      model: "gpt-5",
      input: [{ role: "user", content: "raw-nonstream" }],
    });
    expect(res.status).toBe(400);
  });
});

describe("GET /v1/responses/{id} retrieve / resume", () => {
  it("re-streams a fixture-driven suffix and records the query in the journal", async () => {
    const retrieveFixture: Fixture = {
      match: { endpoint: "responses-retrieve" },
      response: {
        rawStream: [
          {
            event: "response.output_text.delta",
            data: { type: "response.output_text.delta", sequence_number: 2, delta: "lo" },
          },
          {
            event: "response.completed",
            data: { type: "response.completed", sequence_number: 3 },
          },
        ],
      },
    };
    instance = await createServer([retrieveFixture]);
    const res = await request(
      "GET",
      `${instance.url}/v1/responses/resp-resume-1?stream=true&starting_after=1`,
    );

    expect(res.status).toBe(200);
    expect(res.headers["content-type"]).toBe("text/event-stream");
    const parsed = frames(res.body);
    expect(parsed.map((f) => f.event)).toEqual([
      "response.output_text.delta",
      "response.completed",
    ]);

    const journal = await request("GET", `${instance.url}/__aimock/journal`);
    expect(journal.status).toBe(200);
    expect(journal.body).toContain("starting_after=1");
  });

  it("returns 404 when no retrieve fixture matches", async () => {
    instance = await createServer([]);
    const res = await request("GET", `${instance.url}/v1/responses/resp-missing?stream=true`);
    expect(res.status).toBe(404);
  });
});
