# Floo integration - leanctx compression sidecar, hosted

A deployable prompt-compression service on [Floo](https://getfloo.com): the same
containerized leanctx sidecar as the [InsForge](../insforge/) and
[ClawRouter](../clawrouter/) integrations, but hosted as a Floo app instead of
self-run next to a gateway. Floo runs agents' web apps in production (hosting,
managed Postgres, auth, scheduled jobs, storage, secrets/env, and logs, managed
through its MCP server and API), so an agent can stand this sidecar up, set its
env vars, and read its logs without operating a host.

Any caller that can POST an OpenAI-format message list can use it: a gateway, a
proxy, or an agent runtime. The sidecar adds an **LLMLingua-2 semantic pass**
over the prose in each chat request before it goes upstream, cutting prompt
tokens (and therefore the upstream bill) with no change to the caller's API.
Code, tracebacks, tool results, and multimodal content are forwarded
**verbatim**, so nothing load-bearing is dropped.

```
caller (gateway / proxy / agent runtime)
   └─ POST /compress  ── HTTPS ──▶  leanctx sidecar on Floo (this directory)
                                       LLMLingua-2 on prose, tool turns verbatim
   └─ upstream model API  (fewer prompt tokens)
```

Unlike the InsForge and ClawRouter integrations there is no connector here:
those hook a specific gateway, while this directory is just the hosted
service, and the caller side is the generic `/compress` contract below
(fail-open: on any error or timeout, send the original messages upstream).

> This is the *serving* sidecar. It differs from the repo-root
> [`Dockerfile`](../../Dockerfile), which is a base image that just
> pre-installs leanctx: this one **runs** `leanctx-serve` with the model
> baked in, and builds leanctx from the in-repo source (no PyPI release
> needed). The image is large (CPU torch plus the ~1.2 GB LLMLingua-2
> weights) and CPU inference is multi-second per call, so size the Floo app
> accordingly and gate calls to large requests.

---

## Deploy on Floo

Floo is managed through its remote MCP server, so the shortest path is to
point your agent at it and ask it to deploy this directory:

1. Add the Floo MCP server to your agent's MCP config. It is a remote
   Streamable HTTP server; authenticate with OAuth, or with a Floo API key
   sent as a Bearer token:

   ```json
   {
     "mcpServers": {
       "floo": {
         "type": "http",
         "url": "https://api.getfloo.com/mcp",
         "headers": { "Authorization": "Bearer ${FLOO_KEY}" }
       }
     }
   }
   ```

   (`floo` is the server name in your config; the product is Floo. Setup
   details: https://getfloo.com/docs/guides/mcp)

2. Ask the agent to create a Floo app from
   `integrations/floo/Dockerfile` (build context: the repo root), with the
   env vars from [`.env.example`](.env.example) set as the app's env/secrets.
   The container listens on `$PORT` if the platform injects one, otherwise
   on 8459, and answers `GET /health` for probes. Startup warmup loads the
   model before serving, so allow a generous health-check start period
   (the Dockerfile uses 90s).

3. Smoke the deployed app:

   ```bash
   LEANCTX_URL=https://<your-floo-app> ./integrations/floo/scripts/smoke.sh
   ```

   `smoke.sh` should print something like:

   ```
   ==> GET https://<your-floo-app>/health
   {"status":"ok","mode":"on"}
   ==> POST https://<your-floo-app>/compress  (prose + tool; expect prose shrinks, tool verbatim)
     method=hybrid  in=4879  out=2369  ratio=0.486
     OK — saved 51.4% on prose; tool verbatim
   smoke: PASS
   ```

   (Numbers are illustrative, from the InsForge sidecar's smoke run; the
   same image and contract.)

4. Point your caller at `https://<your-floo-app>/compress`, fail-open: if
   the sidecar is unreachable, slow, or returns anything that fails your
   checks, send the original uncompressed request upstream. A compression
   outage should cost savings, never availability.

> **Access control:** `leanctx-serve` has no built-in authentication, so do
> not leave a deployed sidecar open to the public internet. Keep it private
> to your callers (for example behind Floo's sign-in/access controls for the
> app, or only reachable from the gateway that calls it), since anyone who
> can reach `/compress` can spend its CPU.

### Local check first (optional)

The same image runs anywhere Docker does, which is a good way to verify the
build before deploying:

```bash
# from the repo root
docker build -f integrations/floo/Dockerfile -t leanctx-floo:cpu .
docker run --rm -p 8459:8459 --env-file integrations/floo/.env.example leanctx-floo:cpu
./integrations/floo/scripts/smoke.sh   # in another terminal
```

---

## The `/compress` contract

The service is a pure function over a message list: same shape in, same shape
out, message count preserved. (Identical to the InsForge/ClawRouter sidecars;
repeated here so this directory stands alone.)

**`POST /compress`**

```jsonc
// request
{
  "messages": [
    { "role": "system",    "content": "..." },
    { "role": "user",      "content": "<long prose>" },
    { "role": "assistant", "content": "..." },
    { "role": "tool",      "content": "<tool result>" }   // forwarded VERBATIM
  ]
}
```

```jsonc
// response
{
  "messages": [ /* same list, eligible prose turns compressed in place */ ],
  "stats": {
    "input_tokens": 4879,
    "output_tokens": 2369,
    "ratio": 0.486,            // output/input, lower is more compression
    "method": "hybrid",        // or "passthrough" when nothing was eligible
    "cost_usd": 0.0            // 0 for local LLMLingua-2
  },
  "compressed_message_count": 1
}
```

**Contract guarantees** (what a caller can rely on):

- **Message count is preserved**: one-in-one-out per message; splice back by index.
- **Only `system` / `user` / `assistant` turns with *string* `content` are
  eligible.** `tool` messages and any non-string (multimodal / content-list)
  message are returned **byte-for-byte unchanged**.
- **Short turns are protected**: turns under `LEANCTX_SERVER_THRESHOLD`
  (default 1500 tokens) pass through uncompressed.
- **Fail-open is the caller's job**: fall back to the un-compressed messages
  on any error or timeout, so compression can never break a request.

**`GET /health`** → `{"status":"ok","mode":"on"}`: for platform probes.

---

## Configuration

All optional; the image ships with the same defaults as the other sidecars.
Set them as Floo app env vars/secrets (see [`.env.example`](.env.example)).

| Env var | Default | Meaning |
|---|---|---|
| `LEANCTX_SERVER_MODE` | `on` | `on` compresses; `off` = passthrough smoke test (no model load) |
| `LEANCTX_SERVER_THRESHOLD` | `1500` | Don't compress turns below this many tokens |
| `LEANCTX_SERVER_LINGUA_RATIO` | `0.5` | Fraction of prose tokens to **keep** (lower = more aggressive) |
| `LEANCTX_SERVER_LINGUA_DEVICE` | `cpu` | Inference device (`cuda` / `mps` where available) |
| `LEANCTX_SERVER_DEDUP` | `off` | Leave off unless leanctx is the only dedup layer |
| `LEANCTX_SERVER_CONFIG` | — | Full JSON Middleware config; wins over all of the above |
| `PORT` | `8459` | Port to listen on, if the platform injects one |
