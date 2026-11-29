# HTTP agent

For an agent behind an HTTPS endpoint, anywhere. The SDK calls it once per turn; its spans must
reach CloudWatch (`aws/spans`, or the group you pass to `--event-log-group`).

## With a bearer token

[bearer-token.json](../../examples/agents/bearer-token.json):

```json
{
  "url": "https://agent.example.com/invoke",
  "request": {"template": {"prompt": "{{input}}"}},
  "headers": {"X-Session-Id": "{{sessionId}}"},
  "auth": "ENV:AGENT_TOKEN",
  "timeoutSeconds": 60
}
```

```bash
export AGENT_TOKEN=<token>
experiments run \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint examples/agents/bearer-token.json \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json --agentcore-region us-east-1
```

The agent must set `session.id` on its spans from the session id it's given, here the
`X-Session-Id` header.

## With an API key header

[api-key.json](../../examples/agents/api-key.json) sends the value as `x-api-key: <value>`, with no
`Bearer` prefix, and reads the answer from the reply's `text` field:

```json
"auth": "ENV:AGENT_API_KEY",
"authHeader": "x-api-key",
"authScheme": "",
"response": {"outputPath": "text"}
```

## With SigV4

For AWS-hosted endpoints that use IAM auth. The request is signed with your credentials
(`--profile` applies):

| Spec | Endpoint |
|---|---|
| [sigv4-agentcore.json](../../examples/agents/sigv4-agentcore.json) | An AgentCore Runtime over HTTPS (`SIGV4:bedrock-agentcore`) |
| [sigv4-lambda-url.json](../../examples/agents/sigv4-lambda-url.json) | A Lambda function URL with IAM auth (`SIGV4:lambda`) |

SigV4 signs only for these agent endpoints, and API Gateway's `execute-api` hosts; see
[Where SIGV4 signs](../agents.md#where-sigv4-signs).

## Trying it locally

Plain `http://` works for `localhost`, so you can point a spec at an agent on your machine:

```json
{"url": "http://127.0.0.1:8080/invoke", "request": {"template": {"prompt": "{{input}}"}}}
```

See [Agents](../agents.md) for every spec field.
