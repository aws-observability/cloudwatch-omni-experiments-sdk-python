# Multi-turn cases

A case with several turns runs them in order, in one session, so the agent can remember earlier
turns.

In a local file ([cases.jsonl](../../examples/datasets/cases.jsonl)):

```json
{"case_id": "follow-up", "turns": [{"input": "My order number is 1234."}, {"input": "What was my order number?", "expected_response": "1234"}]}
```

In an AgentCore dataset, a predefined scenario with several turns works the same way.

```bash
experiments run \
  --dataset examples/datasets/cases.jsonl \
  --agent-endpoint <runtime ARN or spec file> \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json --agentcore-region us-east-1
```

How a multi-turn case is scored:

- A **session-level** evaluator (for example `Builtin.GoalSuccessRate`) scores the whole session
  once.
- A **trace-level** evaluator (for example `Builtin.Helpfulness`) scores each turn, and the case
  gets the **lowest** score. One weak turn fails the case.
- If a turn fails, later turns aren't run or reported, and the case isn't scored.

`experiments run` reads multi-turn cases from an AgentCore dataset or a local `.jsonl` file (see
[Datasets](../datasets.md)); a hosted run needs an AgentCore dataset.
