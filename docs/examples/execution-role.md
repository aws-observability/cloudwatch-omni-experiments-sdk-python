# Hosted run with an execution role

The service assumes an IAM role in your account for the experiment's runs, instead of keeping a
copy of your credentials. Creating an experiment needs one: the SDK refuses a create without
`--execution-role-arn`.

1. **Create the role** with the trust policy and permissions policy in
   [Permissions](../permissions.md#with-an-execution-role).
2. **Give yourself `iam:PassRole`** on the role, plus the Experiments actions.
3. **Create the experiment with the role**, on the first `start`:

```bash
experiments start --experiment release-gate \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --dataset agentcore:<datasetId>@<version> --service-name <service.name> --environment prod \
  --trace-log-group aws/spans --rule examples/rules/release.json \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --wait
```

The role is set when the experiment is created. Later runs leave `--execution-role-arn` out and
use the experiment's role:

```bash
experiments start --experiment release-gate --agent-endpoint <runtime ARN> \
  --dataset agentcore:<datasetId>@<version> --rule examples/rules/release.json --wait
```

To change the role, use `experiments update`, which needs `iam:PassRole` on the new role. The
configuration is replaced in full: pass `--results-log-group` with the role, and repeat
`--trace-log-group` (left out, the trace log groups are cleared). No run may be `RUNNING` or
`STOPPING`:

```bash
experiments update release-gate \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role-2 \
  --results-log-group <results log group> --trace-log-group aws/spans
```

`experiments get release-gate` shows the role.

| Error | Fix |
|---|---|
| `is not authorized to perform: iam:PassRole` | Step 2 |
| `EXECUTION_ROLE_NOT_ASSUMABLE` | The trust policy (step 1) |
| `EXECUTION_ROLE_REQUIRED` | The experiment has no execution role: create it with `--execution-role-arn`, or give it one with `experiments update` |
| `creating it needs an execution role` (exit 3) | Creating an experiment needs `--execution-role-arn` |
