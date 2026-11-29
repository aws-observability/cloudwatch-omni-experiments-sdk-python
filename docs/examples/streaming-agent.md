# Streamed replies

If the agent replies with `text/event-stream` (SSE) or newline-delimited JSON, the SDK reads the
stream to the end and joins the text of each event. Usually nothing extra is needed.

## When the stream mixes in other text

AG-UI streams send tool-call arguments under `delta`, the same field as the message text. Without
a filter, the recorded answer for a weather question looked like this:

```text
{"city": "Paris"}The weather in Paris is sunny and 22 degrees Celsius.
```

Keep only the message events with `eventFilter`
([ag-ui-stream.json](../../examples/agents/ag-ui-stream.json)):

```json
"response": {
  "outputPath": "delta",
  "eventFilter": {"field": "type", "values": ["TEXT_MESSAGE_CONTENT"]}
}
```

```bash
experiments run \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint examples/agents/ag-ui-stream.json \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json --agentcore-region us-east-1 \
  --concurrency 1
```

The recorded answer is then the message text only.

`field` is a dotted path into each event, and `values` lists the event types to keep. Events
without the field are dropped.

AG-UI servers built with `ag-ui-strands` don't set `session.id` on their spans. Put the session id
into OpenTelemetry baggage per request, or nothing can be scored.
