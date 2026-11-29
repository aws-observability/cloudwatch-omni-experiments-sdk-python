# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from omni_experiments.datasets import load_local_dataset, validate_case_ids
from omni_experiments.errors import UsageError
from omni_experiments.rules import load_rule
from omni_experiments.runner import run_evaluators

if TYPE_CHECKING:
    from pathlib import Path


def criterion(evaluator_id: str, **threshold: object) -> dict[str, object]:
    return {"evaluator": {"evaluatorId": evaluator_id, "threshold": threshold}}


def gate(
    metric: str, side: str, value: float, evaluator_id: str | None = None
) -> dict[str, object]:
    body: dict[str, object] = {"evaluatorId": evaluator_id} if evaluator_id else {}
    return {"metric": {metric: body}, "bound": {side: value}}


class TestRules:
    def test_the_evaluator_form_becomes_criteria_and_gates_in_a_fixed_order(self) -> None:
        loaded = load_rule(
            {
                "minPassRate": 0.9,
                "maxNotScoredRate": 0.1,
                "evaluators": [
                    {"evaluatorId": "A", "minScore": 0.7, "minAverage": 0.8},
                    {"evaluatorId": "B", "passLabels": ["Yes"]},
                ],
            }
        )
        assert loaded.rule == {
            "source": "INLINE",
            # Each evaluator is a case criterion, in the file's order.
            "caseCriteria": [criterion("A", minScore=0.7), criterion("B", passLabels=["Yes"])],
            # notScoredRate, then passRate, then each minAverage in evaluator order.
            "gates": [
                gate("notScoredRate", "max", 0.1),
                gate("passRate", "min", 0.9),
                gate("evaluatorAverage", "min", 0.8, "A"),
            ],
        }
        assert loaded.rating_scales == {"A": "NUMERIC", "B": "CATEGORICAL"}

    def test_file_rule_is_source_file_and_named_after_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "release.json"
        path.write_text(
            json.dumps({"minPassRate": 1, "evaluators": [{"evaluatorId": "A", "minScore": 1}]})
        )
        loaded = load_rule(path)
        assert loaded.rule["source"] == "FILE" and loaded.rule["name"] == "release"

    def test_maxnotscoredrate_is_omitted_when_not_given_so_the_service_default_applies(
        self,
    ) -> None:
        loaded = load_rule({"minPassRate": 1, "evaluators": [{"evaluatorId": "A", "minScore": 1}]})
        assert loaded.rule["gates"] == [gate("passRate", "min", 1.0)]

    def test_the_default_not_scored_bound_given_explicitly_is_left_to_the_service(self) -> None:
        rule = {"minPassRate": 1, "maxNotScoredRate": 0.05, "evaluators": [
            {"evaluatorId": "A", "minScore": 1}]}  # fmt: skip
        assert load_rule(rule).rule["gates"] == [gate("passRate", "min", 1.0)]

    def test_the_same_rule_always_translates_the_same_way(self) -> None:
        rule = {"name": "r", "minPassRate": 0.5, "maxNotScoredRate": 0, "evaluators": [
            {"evaluatorId": "B", "minScore": 1, "minAverage": 2},
            {"evaluatorId": "A", "minScore": 1, "minAverage": 3}]}  # fmt: skip
        first, second = load_rule(rule).rule, load_rule(json.dumps(rule)).rule
        assert json.dumps(first) == json.dumps(second)
        assert [next(iter(g["metric"])) for g in first["gates"]] == [
            "notScoredRate", "passRate", "evaluatorAverage", "evaluatorAverage"]  # fmt: skip
        assert [g["metric"].get("evaluatorAverage") for g in first["gates"][2:]] == [
            {"evaluatorId": "B"}, {"evaluatorId": "A"}]  # fmt: skip

    @pytest.mark.parametrize(
        ("bad", "fragment"),
        [
            ({"evaluators": [{"evaluatorId": "A", "minScore": 1}]}, "minPassRate is required"),
            (
                {"minPassRate": 2, "evaluators": [{"evaluatorId": "A", "minScore": 1}]},
                "between 0 and 1",
            ),
            (
                {"minPassRate": True, "evaluators": [{"evaluatorId": "A", "minScore": 1}]},
                "must be a number",
            ),
            ({"minPassRate": 1, "evaluators": []}, "non-empty"),
            ({"minPassRate": 1, "evaluators": [{"evaluatorId": "A"}]}, "exactly one of"),
            (
                {
                    "minPassRate": 1,
                    "evaluators": [{"evaluatorId": "A", "minScore": 1, "passLabels": ["Y"]}],
                },
                "exactly one of",
            ),
            (
                {"minPassRate": 1, "evaluators": [{"evaluatorId": "A", "passLabels": []}]},
                "non-empty strings",
            ),
            (
                {
                    "minPassRate": 1,
                    "evaluators": [{"evaluatorId": "A", "passLabels": ["Y"], "minAverage": 1}],
                },
                "numeric evaluator",
            ),
            (
                {
                    "minPassRate": 1,
                    "evaluators": [
                        {"evaluatorId": "A", "minScore": 1},
                        {"evaluatorId": "A", "minScore": 1},
                    ],
                },
                "more than once",
            ),
        ],
    )
    def test_invalid_rules_are_usage_errors(self, bad: dict[str, object], fragment: str) -> None:
        with pytest.raises(UsageError, match=fragment):
            load_rule(bad)

    @pytest.mark.parametrize(
        ("inline", "field"),
        [
            ('{"minPassRate":0.5,"evaluators":[{"evaluatorId":"A","minScore":NaN}]}', "minScore"),
            (
                '{"minPassRate":0.5,"evaluators":[{"evaluatorId":"A","minScore":Infinity}]}',
                "minScore",
            ),
            (
                '{"minPassRate":0.5,"evaluators":[{"evaluatorId":"A","minScore":-Infinity}]}',
                "minScore",
            ),
            (
                '{"minPassRate":0.5,"evaluators":'
                '[{"evaluatorId":"A","minScore":1,"minAverage":NaN}]}',
                "minAverage",
            ),
        ],
    )
    def test_non_finite_thresholds_are_usage_errors(self, inline: str, field: str) -> None:
        with pytest.raises(UsageError, match=f"{field} must be a finite number"):
            load_rule(inline)

    def test_finite_and_negative_thresholds_are_still_accepted(self) -> None:
        loaded = load_rule(
            {
                "minPassRate": 0.5,
                "evaluators": [{"evaluatorId": "A", "minScore": -1.5, "minAverage": 0}],
            }
        )
        assert loaded.rule["caseCriteria"] == [criterion("A", minScore=-1.5)]
        assert loaded.rule["gates"][1] == gate("evaluatorAverage", "min", 0.0, "A")

    def test_the_api_form_is_checked_and_sent_as_it_is(self) -> None:
        native = {
            "name": "native",
            "caseCriteria": [criterion("A", minScore=0.7), criterion("B", passLabels=["Yes"])],
            "gates": [
                gate("passRate", "min", 0.9),
                gate("evaluatorAverage", "min", 0.8, "C"),
                gate("notScoredRate", "max", 0.05),
            ],
        }
        loaded = load_rule(native)
        assert loaded.rule == {"source": "INLINE", **native}
        # C has no criterion; averaging it means it must be numeric.
        assert loaded.rating_scales == {"A": "NUMERIC", "B": "CATEGORICAL", "C": "NUMERIC"}
        assert loaded.evaluator_ids == ["A", "B", "C"]

    def test_the_api_form_may_gate_on_run_metrics_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "smoke.yaml"
        path.write_text("gates:\n  - metric: {notScoredRate: }\n    bound: {max: 0.2}\n")
        loaded = load_rule(path)
        assert loaded.rule == {
            "source": "FILE",
            "name": "smoke",
            "caseCriteria": [],
            "gates": [gate("notScoredRate", "max", 0.2)],
        }
        assert loaded.evaluator_ids == []

    @pytest.mark.parametrize(
        ("bad", "fragment"),
        [
            ({"caseCriteria": [], "gates": []}, "1 to 20"),
            (
                {
                    "caseCriteria": [criterion("A", minScore=1)] * 21,
                    "gates": [gate("passRate", "min", 1)],
                },
                "at most 20",
            ),
            ({"gates": [gate("passRate", "max", 0.5)]}, "passRate takes a min bound, not max"),
            ({"gates": [gate("notScoredRate", "min", 0.5)]}, "takes a max bound"),
            (
                {
                    "caseCriteria": [criterion("A", minScore=0.5)],
                    "gates": [gate("evaluatorAverage", "max", 1, "A")],
                },
                "'A' is HIGHER_IS_BETTER (its minScore) and LOWER_IS_BETTER",
            ),
            ({"gates": [gate("passRate", "min", 1.5)]}, "between 0 and 1"),
            ({"gates": [gate("evaluatorAverage", "min", float("nan"), "A")]}, "finite"),
            ({"gates": [gate("passRate", "min", 0.5)] * 2}, "repeats the passRate gate"),
            (
                {
                    "gates": [
                        {
                            "metric": {"passRate": {}},
                            "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}},
                        }
                    ]
                    * 2
                },
                "repeats the passRate vsControl gate",
            ),
            (
                {"gates": [gate("evaluatorAverage", "min", 1, "A")] * 2},
                "repeats the evaluatorAverage of 'A' gate",
            ),
            ({"gates": [{"metric": {"latency": {}}, "bound": {"max": 1}}]}, "exactly one of"),
            (
                {"gates": [{"metric": {"passRate": {}, "notScoredRate": {}}, "bound": {"min": 1}}]},
                "exactly one",
            ),
            (
                {"gates": [{"metric": {"passRate": {"x": 1}}, "bound": {"min": 1}}]},
                "takes no value",
            ),
            ({"gates": [{"metric": {"evaluatorAverage": {}}, "bound": {"min": 1}}]}, "evaluatorId"),
            ({"gates": [gate("passRate", "min", 1)], "minPassRate": 1}, "two rule forms"),
            (
                {
                    "caseCriteria": [criterion("A", minScore=1)] * 2,
                    "gates": [gate("passRate", "min", 1)],
                },
                "more than one case criterion",
            ),
            (
                {
                    "caseCriteria": [criterion("A", passLabels=["Y"])],
                    "gates": [gate("evaluatorAverage", "min", 1, "A")],
                },
                "needs a numeric evaluator",
            ),
            (
                {
                    "caseCriteria": [{"evaluator": {"evaluatorId": "A"}}],
                    "gates": [gate("passRate", "min", 1)],
                },
                "threshold is required",
            ),
            (
                {"caseCriteria": [criterion("A")], "gates": [gate("passRate", "min", 1)]},
                "exactly one of minScore",
            ),
        ],
    )
    def test_an_invalid_api_form_rule_is_a_usage_error(
        self, bad: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(UsageError, match=re.escape(fragment)):
            load_rule(bad)

    def test_control_gates_are_sent_as_they_are_and_need_a_control(self) -> None:
        no_args: dict[str, object] = {}
        vs_control = {"minDelta": -0.02, "mode": "ABSOLUTE"}
        gates = [
            gate("passRate", "min", 0.6),
            {"metric": {"passRate": no_args}, "bound": {"vsControl": vs_control}},
            gate("regressedCases", "max", 3),
            gate("fixedCases", "min", 1),
            gate("unpairedCaseRate", "max", 0.1),
        ]
        loaded = load_rule({"gates": gates})
        assert loaded.rule["gates"] == gates
        assert loaded.needs_control
        assert not load_rule({"gates": [gate("passRate", "min", 0.9)]}).needs_control

    @pytest.mark.parametrize(
        ("bad", "fragment"),
        [
            (
                {
                    "metric": {"regressedCases": {}},
                    "bound": {"vsControl": {"minDelta": 0, "mode": "RATIO"}},
                },
                "regressedCases takes a max bound, not vsControl",
            ),
            (gate("fixedCases", "max", 1), "fixedCases takes a min bound, not max"),
            (gate("unpairedCaseRate", "max", 1.5), "between 0 and 1"),
            (
                {
                    "metric": {"passRate": {}},
                    "bound": {"vsControl": {"minDelta": 0, "mode": "PERCENT"}},
                },
                "mode must be one of ABSOLUTE, RATIO",
            ),
            (
                {"metric": {"passRate": {}}, "bound": {"vsControl": {"mode": "RATIO"}}},
                "must have minDelta and mode",
            ),
        ],
    )
    def test_an_invalid_control_gate_is_a_usage_error(
        self, bad: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(UsageError, match=re.escape(fragment)):
            load_rule({"gates": [bad]})

    def test_unreadable_rule_input_is_a_usage_error(self) -> None:
        with pytest.raises(UsageError, match="neither a file nor inline JSON"):
            load_rule("no-such-file.yaml")
        with pytest.raises(UsageError, match="not valid JSON"):
            load_rule("{not json")


class TestScoreDirection:
    def test_a_max_score_makes_the_evaluator_lower_is_better_in_the_evaluator_form(self) -> None:
        loaded = load_rule(
            {
                "minPassRate": 0.9,
                "evaluators": [
                    {"evaluatorId": "Latency", "maxScore": 2.5, "maxAverage": 1.5},
                    {"evaluatorId": "Quality", "minScore": 0.7, "minAverage": 0.8},
                ],
            }
        )
        assert loaded.rule["caseCriteria"] == [
            criterion("Latency", maxScore=2.5),
            criterion("Quality", minScore=0.7),
        ]
        assert loaded.rule["gates"] == [
            gate("passRate", "min", 0.9),
            gate("evaluatorAverage", "max", 1.5, "Latency"),
            gate("evaluatorAverage", "min", 0.8, "Quality"),
        ]
        assert loaded.rating_scales == {"Latency": "NUMERIC", "Quality": "NUMERIC"}
        assert loaded.lower_is_better == {"Latency"}

    def test_the_evaluators_a_run_declares_carry_lower_is_better_only(self) -> None:
        loaded = load_rule(
            {
                "minPassRate": 0.9,
                "evaluators": [
                    {"evaluatorId": "Latency", "maxScore": 2.5},
                    {"evaluatorId": "Quality", "minScore": 0.7},
                    {"evaluatorId": "Tone", "passLabels": ["polite"]},
                ],
            }
        )
        assert run_evaluators(loaded, ["Extra"]) == [
            {
                "evaluatorId": "Latency",
                "ratingScale": "NUMERIC",
                "scoreDirection": "LOWER_IS_BETTER",
            },
            {"evaluatorId": "Quality", "ratingScale": "NUMERIC"},
            {"evaluatorId": "Tone", "ratingScale": "CATEGORICAL"},
            {"evaluatorId": "Extra"},
        ]

    def test_an_average_max_in_the_api_form_makes_its_evaluator_lower_is_better(self) -> None:
        loaded = load_rule({"gates": [gate("evaluatorAverage", "max", 1.5, "Latency")]})
        assert loaded.lower_is_better == {"Latency"}
        assert loaded.rating_scales == {"Latency": "NUMERIC"}

    def test_score_directions_name_an_evaluator_only_a_control_gate_compares(self) -> None:
        loaded = load_rule(
            {
                "scoreDirections": {"Latency": "LOWER_IS_BETTER", "Quality": "HIGHER_IS_BETTER"},
                "gates": [{"metric": {"regressedScores": {}}}],
            }
        )
        assert loaded.rule["gates"] == [{"metric": {"regressedScores": {}}}]
        assert "scoreDirections" not in loaded.rule  # the SDK's, not the API's
        assert loaded.needs_control
        assert loaded.lower_is_better == {"Latency"}
        assert loaded.evaluator_ids == ["Latency", "Quality"]

    def test_an_explicit_direction_that_agrees_is_accepted(self) -> None:
        loaded = load_rule(
            {
                "minPassRate": 0.5,
                "evaluators": [
                    {"evaluatorId": "A", "maxScore": 1, "scoreDirection": "LOWER_IS_BETTER"},
                    {"evaluatorId": "B", "minScore": 1, "scoreDirection": "HIGHER_IS_BETTER"},
                ],
            }
        )
        assert loaded.lower_is_better == {"A"}

    @pytest.mark.parametrize(
        ("bad", "fragment"),
        [
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [{"evaluatorId": "A", "minScore": 1, "maxScore": 2}],
                },
                "exactly one of minScore, maxScore or passLabels",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [{"evaluatorId": "A", "minScore": 1, "maxAverage": 2}],
                },
                "'A' is HIGHER_IS_BETTER \\(its minScore\\) and LOWER_IS_BETTER \\(its maxAverage\\)",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [{"evaluatorId": "A", "maxScore": 1, "minAverage": 2}],
                },
                "LOWER_IS_BETTER \\(its maxScore\\) and HIGHER_IS_BETTER \\(its minAverage\\)",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [
                        {"evaluatorId": "A", "maxScore": 1, "minAverage": 0, "maxAverage": 2}
                    ],
                },
                "has minAverage and maxAverage",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [
                        {"evaluatorId": "A", "minScore": 1, "scoreDirection": "LOWER_IS_BETTER"}
                    ],
                },
                "LOWER_IS_BETTER \\(its scoreDirection\\) and HIGHER_IS_BETTER \\(its minScore\\)",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [
                        {
                            "evaluatorId": "T",
                            "passLabels": ["ok"],
                            "scoreDirection": "LOWER_IS_BETTER",
                        }
                    ],
                },
                "categorical evaluator \\(passLabels\\) doesn't take",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [{"evaluatorId": "T", "passLabels": ["ok"], "maxAverage": 1}],
                },
                "maxAverage, which needs a numeric evaluator",
            ),
            (
                {
                    "minPassRate": 0.5,
                    "evaluators": [{"evaluatorId": "A", "maxScore": 1, "scoreDirection": "DOWN"}],
                },
                "scoreDirection must be one of HIGHER_IS_BETTER, LOWER_IS_BETTER",
            ),
            (
                {
                    "scoreDirections": {"A": "HIGHER_IS_BETTER"},
                    "caseCriteria": [criterion("A", maxScore=1)],
                    "gates": [gate("passRate", "min", 1)],
                },
                "HIGHER_IS_BETTER \\(its scoreDirections entry\\) and LOWER_IS_BETTER \\(its maxScore\\)",
            ),
            (
                {
                    "scoreDirections": {"T": "LOWER_IS_BETTER"},
                    "caseCriteria": [criterion("T", passLabels=["ok"])],
                    "gates": [gate("passRate", "min", 1)],
                },
                "a categorical evaluator takes no direction",
            ),
            (
                {"scoreDirections": ["A"], "gates": [gate("passRate", "min", 1)]},
                "must map evaluator ids",
            ),
            (
                {"gates": [{"metric": {"regressedScores": {}}, "bound": {"max": 0}}]},
                "regressedScores takes no bound",
            ),
            (
                {
                    "gates": [
                        {"metric": {"regressedScores": {}}},
                        {"metric": {"regressedScores": {}}},
                    ]
                },
                "repeats the regressedScores gate",
            ),
            (
                {
                    "gates": [
                        {
                            "metric": {"regressedScores": {}},
                            "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}},
                        }
                    ]
                },
                "regressedScores takes no bound",
            ),
            (
                {
                    "scoreDirections": {"A": "LOWER_IS_BETTER", "B": "LOWER_IS_BETTER"},
                    "minPassRate": 1,
                    "evaluators": [],
                },
                "two rule forms",
            ),
        ],
    )
    def test_a_direction_the_rule_contradicts_is_a_usage_error(
        self, bad: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(UsageError, match=fragment):
            load_rule(bad)


class TestDatasets:
    def test_jsonl_loads_turns_and_ground_truth(self, tmp_path: Path) -> None:
        path = tmp_path / "multi.jsonl"
        path.write_text(
            json.dumps(
                {
                    "case_id": "c1",
                    "turns": [{"input": "hi", "expected_response": "hello"}, {"input": "bye"}],
                    "assertions": ["greets the user"],
                    "expected_trajectory": ["lookup"],
                }
            )
        )
        loaded = load_local_dataset(path)
        (case,) = loaded.cases
        assert [t.index for t in case.turns] == [0, 1]
        assert (
            case.turns[0].expected_response == "hello" and case.turns[1].expected_response is None
        )
        assert case.assertions == ("greets the user",) and case.expected_trajectory == ("lookup",)

    def test_info_describes_the_file_for_the_run_block(self, dataset_file: Path) -> None:
        info = load_local_dataset(dataset_file).info
        assert (info.source, info.id, info.name, info.case_count) == (
            "FILE",
            "golden",
            "golden.jsonl",
            3,
        )
        assert (
            info.content_hash is not None
            and info.content_hash.startswith("sha256:")
            and len(info.content_hash) == 71
        )

    def test_same_content_gives_the_same_hash_and_different_content_does_not(
        self, tmp_path: Path
    ) -> None:
        a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        a.write_text('{"case_id": "c1", "input": "x"}\n')
        b.write_text('{"case_id": "c1", "input": "x"}\n')
        assert load_local_dataset(a).info.content_hash == load_local_dataset(b).info.content_hash
        b.write_text('{"case_id": "c1", "input": "y"}\n')
        assert load_local_dataset(a).info.content_hash != load_local_dataset(b).info.content_hash

    def test_dataset_id_can_be_set_explicitly(self, dataset_file: Path) -> None:
        assert (
            load_local_dataset(dataset_file, dataset_id="support-golden").info.id
            == "support-golden"
        )

    def test_csv_needs_case_id_and_input_columns(self, tmp_path: Path) -> None:
        good = tmp_path / "d.csv"
        good.write_text("case_id,input,expected_response\nc1,hello,hi\n")
        assert load_local_dataset(good).cases[0].turns[0].expected_response == "hi"
        bad = tmp_path / "bad.csv"
        bad.write_text("id,text\nc1,hello\n")
        with pytest.raises(UsageError, match="case_id and input columns"):
            load_local_dataset(bad)

    def test_bad_and_duplicate_case_ids_fail_up_front(self, tmp_path: Path) -> None:
        dup = tmp_path / "dup.jsonl"
        dup.write_text('{"case_id": "c1", "input": "x"}\n{"case_id": "c1", "input": "y"}\n')
        with pytest.raises(UsageError, match="more than once"):
            load_local_dataset(dup)
        with pytest.raises(UsageError, match="invalid"):
            validate_case_ids(["has space"])
        with pytest.raises(UsageError, match="invalid"):
            validate_case_ids(["x" * 257])

    @pytest.mark.parametrize("name", ["bad.jsonl", "bad.csv"])
    def test_a_file_that_is_not_utf8_is_a_usage_error_not_a_stack_trace(
        self, tmp_path: Path, name: str
    ) -> None:
        path = tmp_path / name
        path.write_bytes(b"case_id,input\nc1,caf\xe9\n")  # Latin-1 e-acute is not valid UTF-8
        with pytest.raises(UsageError, match="not valid UTF-8") as exc:
            load_local_dataset(path)
        assert name in str(exc.value)

    def test_malformed_files_name_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text('{"case_id": "c1", "input": "ok"}\nnot json\n')
        with pytest.raises(UsageError, match=r"bad\.jsonl line 2"):
            load_local_dataset(path)
        empty = tmp_path / "empty.jsonl"
        empty.write_text("\n")
        with pytest.raises(UsageError, match="no cases"):
            load_local_dataset(empty)
        with pytest.raises(UsageError, match="does not exist"):
            load_local_dataset(tmp_path / "missing.jsonl")

    def test_an_extension_dataset_example_loads_with_its_scenario_id(self, tmp_path: Path) -> None:
        # As the CloudWatch Omni extension writes
        # .omni/dataset-versions/<datasetId>/<version>/examples.jsonl:
        # AGENTCORE_EVALUATION_PREDEFINED_V1, keyed by scenario_id and exampleId, with keys the
        # SDK doesn't use.
        path = tmp_path / "examples.jsonl"
        path.write_text(
            json.dumps(
                {
                    "exampleId": "ex-1",
                    "scenario_id": "refund-1",
                    "schema_type": "AGENTCORE_EVALUATION_PREDEFINED_V1",
                    "scenario_description": "A question about returns",
                    "metadata": {"source": "vscode-extension"},
                    "turns": [{"input": "Can I return it?", "expected_response": "Yes"}],
                    "assertions": ["mentions the 30-day window"],
                    "expected_trajectory": ["lookup_order"],
                }
            )
            + "\n"
            + json.dumps({"exampleId": "ex-2", "input": "hi", "expected_response": "hello"})
            + "\n"
        )
        first, second = load_local_dataset(path).cases
        assert first.case_id == "refund-1"
        assert first.turns[0].input == "Can I return it?"
        assert first.turns[0].expected_response == "Yes"
        assert first.assertions == ("mentions the 30-day window",)
        assert first.expected_trajectory == ("lookup_order",)
        # No scenario_id: the exampleId is the case id.
        assert second.case_id == "ex-2"
        assert second.turns[0].expected_response == "hello"

    def test_case_id_comes_before_scenario_id_and_exampleid(self, tmp_path: Path) -> None:
        path = tmp_path / "ids.jsonl"
        path.write_text(
            json.dumps({"case_id": "c1", "scenario_id": "s1", "exampleId": "e1", "input": "x"})
            + "\n"
            + json.dumps({"scenario_id": "s2", "exampleId": "e2", "input": "y"})
            + "\n"
        )
        assert [c.case_id for c in load_local_dataset(path).cases] == ["c1", "s2"]

    @pytest.mark.parametrize(
        ("record", "fragment"),
        [
            ({"input": "x"}, "case_id is required"),
            ({"scenario_id": 7, "input": "x"}, "case_id is required"),
            ({"exampleId": ["e1"], "input": "x"}, "case_id is required"),
            # An empty id isn't passed over for the next field: it is refused, as case_id is.
            ({"scenario_id": "", "exampleId": "e1", "input": "x"}, "is invalid"),
            ({"exampleId": "has space", "input": "x"}, "is invalid"),
        ],
    )
    def test_the_fallback_ids_follow_the_case_id_rules(
        self, tmp_path: Path, record: dict[str, object], fragment: str
    ) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps(record) + "\n")
        with pytest.raises(UsageError, match=fragment):
            load_local_dataset(path)

    def test_a_scenario_id_shared_by_two_examples_is_a_duplicate(self, tmp_path: Path) -> None:
        path = tmp_path / "dup.jsonl"
        path.write_text(
            '{"scenario_id": "s1", "exampleId": "e1", "input": "x"}\n'
            '{"scenario_id": "s1", "exampleId": "e2", "input": "y"}\n'
        )
        with pytest.raises(UsageError, match="more than once"):
            load_local_dataset(path)
