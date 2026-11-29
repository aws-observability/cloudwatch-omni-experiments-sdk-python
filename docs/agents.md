# Agents

`--agent-endpoint` takes an AgentCore Runtime ARN, an HTTPS URL, or an HTTP agent spec file.
Hosted runs (`start`) take a Runtime ARN only.

## What the experiment records

An experiment fixes its **target**: what it tests. Each run records which **version** of that
target it tested. The SDK derives both from `--agent-endpoint`:

| `--agent-endpoint` | The experiment's target | The run's target |
|---|---|---|
| A runtime ARN, `...:runtime/<id>` | `agentCoreRuntime`, that `runtimeArn` | `endpointArn` `<runtime ARN>/runtime-endpoint/<--agent-qualifier, else DEFAULT>` |
| A runtime endpoint ARN, `...:runtime/<id>/runtime-endpoint/<name>` | `agentCoreRuntime`, the runtime ARN (the endpoint part removed) | `endpointArn`, as given |
| An `https://` URL, or a spec file with one | `httpsEndpoint`, `baseUrl` = the URL's origin: `https://host[:port]`, with no path, userinfo, query or fragment | `url`, with userinfo and query removed |
| Anything else (an `http://localhost` agent, or a label with `agent_invoker=`) | `custom` | `endpoint`, as given |

`--agent-version` is the run target's `version` (hosted runs: the service reads it from the
endpoint when the run starts). `experiments get` and `list` show both.

The target is fixed when the experiment is created. A run of another kind, or an endpoint of
another runtime, is refused before anything is sent (exit 3): use another `--experiment` name.

An experiment with a `custom` target takes any client-side run: the run is sent as `custom`, with
the version and the endpoint it would otherwise have (the endpoint ARN or URL, without userinfo,
query or fragment), and the CLI prints a one-line `note:`. To record the agent's own kind, use a
new `--experiment` name. A hosted run (`start`) can't use one: pass a new `--experiment` name.

Whatever the agent, AgentCore scores its spans, so it must be instrumented (ADOT/OpenTelemetry or
OpenInference) and set `session.id` to the session id it is given. Agents built with Strands,
LangGraph, the OpenAI Agents SDK and the Vercel AI SDK can be scored. AgentCore can't score CrewAI spans.

## AgentCore Runtime

```bash
--agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<agent>
```

The SDK calls `InvokeAgentRuntime` with the session id as `runtimeSessionId`.

| Flag | Default |
|---|---|
| `--request-template` | `{"prompt": "{{input}}"}`. `{{input}}` and `{{sessionId}}` are filled in |
| `--agent-qualifier` | The default endpoint |
| `--event-log-group` | `/aws/bedrock-agentcore/runtimes/<runtimeId>-<qualifier>` |
| `--turn-timeout-seconds` | 300 |

## HTTP agents

```bash
--agent-endpoint https://agent.example.com/invoke   # a URL, with every default
--agent-endpoint examples/agents/bearer-token.json  # or a spec file
```

The SDK POSTs a JSON body and sends `traceparent`. It doesn't follow redirects. Plain `http://` is
allowed only for `localhost`, `127.0.0.1` and `::1`. The agent's spans must reach `aws/spans` or
`--event-log-group`.

### The spec

```json
{
  "url": "https://agent.example.com/invoke",
  "request": {"template": {"prompt": "{{input}}"}},
  "response": {"outputPath": "result"},
  "headers": {"X-Session-Id": "{{sessionId}}"},
  "auth": "ENV:AGENT_TOKEN",
  "timeoutSeconds": 60
}
```

| Field | Default | Notes |
|---|---|---|
| `url` | Required | |
| `request.template` | `{"prompt": "{{input}}"}` | The JSON body. `{{input}}` and `{{sessionId}}` are filled in as values, so a case's text can't change the body's shape |
| `response.outputPath` | Found automatically | A dotted path to the answer, for example `result` or `output.text`. Without it, the SDK uses a bare string, or the first of `result`, `response`, `output`, `answer`, `message`, `text`, `content` |
| `response.eventFilter` | None | For streams. See [Streamed replies](#streamed-replies) |
| `headers` | None | Values may use `{{sessionId}}` and `{{traceId}}`. `traceparent`, `host` and `content-length` can't be set |
| `auth` | `NONE` | See [Auth](#auth) |
| `timeoutSeconds` | 60 | Per turn. `--turn-timeout-seconds` overrides it |

### Auth

The spec names where the credential comes from. It never holds the credential.

| `auth` | Sends |
|---|---|
| `NONE` | Nothing |
| `ENV:<VAR>` | `Authorization: Bearer <value of VAR>`. Change the header with `authHeader` and the scheme with `authScheme` (`""` for none), for example `x-api-key: <value>` |
| `SIGV4:<service>` | The request signed with your AWS credentials for that service, for example `SIGV4:bedrock-agentcore` or `SIGV4:lambda`. `--profile` applies. The region comes from the URL, or set `region` |

An unset or empty `ENV:` variable fails before any request. The value is never printed or logged.

#### Where SIGV4 signs

`SIGV4` signs only for an agent endpoint of the service it names, so editing a spec can't send your
signed request to another host or turn it into a call to another AWS API:

| `auth` | `url` |
|---|---|
| `SIGV4:bedrock-agentcore` | `https://bedrock-agentcore.<region>.amazonaws.com/runtimes/<url-encoded runtime ARN>/invocations` |
| `SIGV4:lambda` | A function URL, `https://<url-id>.lambda-url.<region>.on.aws/...` |
| `SIGV4:execute-api` | An API Gateway API, `https://<api-id>.execute-api.<region>.amazonaws.com/...` |

Any other service, host, port or AgentCore path is refused before the run starts, as is a URL with
a user name or password in it, a `region` other than the URL's, and a header the signature sets
(`Authorization`, `X-Amz-*`). Custom domain names and VPC endpoint host names aren't signed for.

An agent spec is code your pipeline runs with its credentials: review changes to it as you would
changes to the pipeline, and don't run specs from untrusted pull requests in a job that has AWS
credentials. That holds for `ENV:` too, whose token goes to whatever `url` the spec names.

### Streamed replies

A reply that is `text/event-stream` (SSE) or newline-delimited JSON is read to the end, and the text
of each event is joined. Events with no text at the answer path (role, usage, finish events) are
skipped.

Some streams put other text under the same field as the answer. AG-UI sends tool-call arguments
under `delta`, next to the message text. `eventFilter` keeps only the events you want:

```json
"response": {
  "outputPath": "delta",
  "eventFilter": {"field": "type", "values": ["TEXT_MESSAGE_CONTENT"]}
}
```

### Sample specs

| File | Shows |
|---|---|
| [bearer-token.json](../examples/agents/bearer-token.json) | `ENV:` bearer token and a session header |
| [api-key.json](../examples/agents/api-key.json) | `ENV:` sent as `x-api-key`, with `outputPath` |
| [sigv4-agentcore.json](../examples/agents/sigv4-agentcore.json) | An AgentCore Runtime called over HTTPS with SigV4 |
| [sigv4-lambda-url.json](../examples/agents/sigv4-lambda-url.json) | A Lambda function URL with IAM auth |
| [ag-ui-stream.json](../examples/agents/ag-ui-stream.json) | An AG-UI stream with `eventFilter` |
