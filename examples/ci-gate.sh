#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Sample CI gate: run a hosted evaluation and block the job unless it passes.
#
# The service runs the evaluation on AgentCore; this job only starts it and waits. The exit code
# is the gate: 0 passed (or the rule is absent), 1 failed, 2 did not finish, 3 usage or setup error.
# The first run creates the experiment; later runs add a run to it.
#
# Required environment:
#   EXPERIMENT        experiment name
#   AGENT_ARN         AgentCore Runtime (endpoint) ARN under test
#   DATASET_ID        AgentCore dataset id
#   DATASET_VERSION   the dataset's published version to test, for example 3 (a hosted run needs
#                     one; `experiments agentcore-datasets get <datasetId>` lists them)
#   SERVICE_NAME      the agent's service.name on its spans (not always the runtime's name)
#   ENVIRONMENT       the agent's deployment environment, for example staging
#   TRACE_LOG_GROUPS  space-separated log groups that hold the agent's spans: aws/spans and the
#                     agent's event log group
#   RULE              a rule file, or inline JSON
#   EXECUTION_ROLE_ARN  the IAM role the service assumes for the experiment's runs; creating the
#                     experiment needs it, and later runs must name the same one
# Optional:
#   GIT_SHA           recorded on the run as metadata
#   TIMEOUT_SECONDS   stop waiting after this long (default 1800); the run itself carries on
#   EXPERIMENTS_FLAGS extra flags for every call, for example --region us-west-2
set -uo pipefail

for name in EXPERIMENT AGENT_ARN DATASET_ID DATASET_VERSION SERVICE_NAME ENVIRONMENT \
  TRACE_LOG_GROUPS RULE EXECUTION_ROLE_ARN; do
  if [ -z "${!name:-}" ]; then
    echo "gate: ${name} is not set" >&2
    exit 3
  fi
done

trace_flags=()
for group in ${TRACE_LOG_GROUPS}; do
  trace_flags+=(--trace-log-group "${group}")
done

metadata_flags=()
if [ -n "${GIT_SHA:-}" ]; then
  metadata_flags+=(--metadata "gitCommit=${GIT_SHA}")
fi

# shellcheck disable=SC2086  # EXPERIMENTS_FLAGS is a list of flags on purpose
experiments start \
  --experiment "${EXPERIMENT}" \
  --agent-endpoint "${AGENT_ARN}" \
  --dataset "agentcore:${DATASET_ID}@${DATASET_VERSION}" \
  --service-name "${SERVICE_NAME}" \
  --environment "${ENVIRONMENT}" \
  "${trace_flags[@]}" \
  --execution-role-arn "${EXECUTION_ROLE_ARN}" \
  --rule "${RULE}" \
  ${metadata_flags[@]+"${metadata_flags[@]}"} \
  --wait --poll-seconds 15 --timeout-seconds "${TIMEOUT_SECONDS:-1800}" \
  ${EXPERIMENTS_FLAGS:-}
status=$?

case "${status}" in
  0) echo "gate: passed" ;;
  1) echo "gate: FAILED, blocking the merge" >&2 ;;
  2) echo "gate: the run did not finish; see the run id above" >&2 ;;
  *) echo "gate: setup or usage error (exit ${status})" >&2 ;;
esac
exit "${status}"
