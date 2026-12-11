"""Scenario classification and optional time-annotated event evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import uuid
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.replay_video import replay_video
from intrusion_system.events.storage import atomic_json

GROUND_TRUTH = {
    "walking_person.mp4": {"is_positive": True, "expected_min_events": 1},
    "stationary_person.mp4": {"is_positive": True, "expected_min_events": 1},
    "distant_person.mp4": {"is_positive": True, "expected_min_events": 1},
    "multiple_people.mp4": {"is_positive": True, "expected_min_events": 2},
    "wind_blown_trees.mp4": {"is_positive": False},
    "shadows_and_lighting.mp4": {"is_positive": False},
    "night_scene.mp4": {"is_positive": True, "expected_min_events": 1},
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score_events(predictions, annotations):
    """Match alarms one-to-one to independent time intervals using augmenting paths.

    Annotations need start_seconds/end_seconds; class_name and zone_name are
    optional constraints. Additional alarms in one interval are false positives.
    """
    for item in annotations:
        if not 0 <= item["start_seconds"] <= item["end_seconds"]:
            raise ValueError("Invalid event annotation interval")
    edges = [[j for j, item in enumerate(annotations)
              if item["start_seconds"] <= pred["time_seconds"] <= item["end_seconds"]
              and all(key not in item or item[key] == pred.get(key) for key in ("class_name", "zone_name"))]
             for pred in predictions]
    matched = {}
    def assign(index, visited):
        for target in edges[index]:
            if target in visited:
                continue
            visited.add(target)
            if target not in matched or assign(matched[target], visited):
                matched[target] = index
                return True
        return False
    tp = sum(assign(i, set()) for i in range(len(predictions)))
    fp, fn = len(predictions) - tp, len(annotations) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def summarize_scenarios(rows):
    tp = fp = tn = fn = false_alarms = 0
    negative_seconds = 0.0
    for row in rows:
        truth, result = row["truth"], row["result"]
        alarms = result["confirmed_events"]
        if truth["is_positive"]:
            threshold = truth.get("expected_min_events", 1)
            if threshold < 1:
                raise ValueError("Positive scenarios must require at least one event")
            tp += alarms >= threshold
            fn += alarms < threshold
        else:
            fp += alarms > 0
            tn += alarms == 0
            false_alarms += alarms
            negative_seconds += result["evaluated_media_seconds"]
    return {"scenario_tp": tp, "scenario_fp": fp, "scenario_tn": tn, "scenario_fn": fn,
            "scenario_precision": ratio(tp, tp + fp), "scenario_recall": ratio(tp, tp + fn),
            "scenario_accuracy": ratio(tp + tn, len(rows)), "negative_video_seconds": negative_seconds,
            "false_alarm_events": false_alarms,
            "false_alarms_per_negative_hour": ratio(false_alarms * 3600, negative_seconds)}


def evaluate_all(footage_dir="data/test_footage", config_path="config/config.yaml",
                 output_root="data/evaluations", annotations_path=None, config_overrides=None):
    root = Path(output_root).resolve() / ("dataset_" + uuid.uuid4().hex[:12])
    root.mkdir(parents=True)
    annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8")) if annotations_path else None
    rows, missing = [], []
    event_totals = {"tp": 0, "fp": 0, "fn": 0}
    annotated_videos = []
    for name, truth in GROUND_TRUTH.items():
        video = Path(footage_dir) / name
        if not video.is_file():
            missing.append(name)
            continue
        result = replay_video(video, config_path, output_root=root, config_overrides=config_overrides)
        row = {"scenario": name, "truth": truth, "result": result}
        if annotations is not None and name in annotations:
            row["event_metrics"] = score_events(result["predictions"], annotations[name])
            annotated_videos.append(name)
            for key in event_totals:
                event_totals[key] += row["event_metrics"][key]
        rows.append(row)
    event_metrics = None
    if annotated_videos:
        tp, fp, fn = (event_totals[k] for k in ("tp", "fp", "fn"))
        event_metrics = dict(event_totals, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                             f1=ratio(2 * tp, 2 * tp + fp + fn))
    report = {"summary": summarize_scenarios(rows), "evaluated_scenarios": len(rows),
              "missing_scenarios": missing, "coverage_complete": not missing,
              "event_metrics": event_metrics, "event_annotated_videos": annotated_videos, "scenarios": rows,
              "interpretation": "Scenario thresholds are acceptance checks. Event precision/recall require independent interval annotations; synthetic fixtures do not establish field accuracy."}
    atomic_json(root / "evaluation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footage-dir", default="data/test_footage")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output-root", default="data/evaluations")
    parser.add_argument("--annotations")
    args = parser.parse_args()
    print(json.dumps(evaluate_all(args.footage_dir, args.config, args.output_root, args.annotations), indent=2))
