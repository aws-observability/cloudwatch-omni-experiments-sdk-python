# A/B comparison

Run two versions of your agent under the same experiment, labeled with `--metadata`, then compare
the runs.

```bash
experiments run --experiment support-agent-prompts \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint <agent ARN or spec> \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json \
  --run-id prompt-a --metadata promptVersion=A

experiments run --experiment support-agent-prompts \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint <agent ARN or spec> \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json \
  --run-id prompt-b --metadata promptVersion=B
```

Then:

```bash
experiments list <experimentId>            # both runs, newest first
experiments get <experimentId> prompt-a    # verdict and per-evaluator scores
experiments get <experimentId> prompt-b
```

An experiment fixes its target (an AgentCore Runtime, an HTTPS service's origin, or a custom
target); each run names its own dataset and declares its own evaluators. Within it, each run can test another
version of the target: a different endpoint of the same runtime (an endpoint ARN, or
`--agent-qualifier`), a different URL on the same origin, or anything behind the same endpoint (a
prompt, a model setting). Record which one ran with `--agent-version` and `--metadata`;
`experiments list <experimentId>` shows each run's version. A different runtime or origin needs a
different experiment.

Name the experiment with `--experiment` when the endpoints differ: without it, the experiment's
name is derived from the endpoint, so each endpoint gets its own.
