#!/usr/bin/env python3
"""Run the epilepsy research agent against one registered EDF recording."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.context import EEGSessionContext
from agent.logging import SessionJSONLogger
from agent.react import EpilepsyReActAgent
from epilepsy.runtime.predictor import CheckpointPredictor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "epilepsy_config.json"
EXIT_COMMANDS = {"exit", "quit", "q", "退出", "结束"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Configuration root must be a JSON object")
    payload["_config_path"] = str(config_path)
    return payload


def _resolve_project_path(value: str | None) -> str:
    if not value:
        return ""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())


def prepare_config(args: argparse.Namespace) -> dict[str, Any]:
    config = copy.deepcopy(load_config(args.config))
    inference = dict(config.get("inference") or {})
    checkpoint = args.checkpoint if args.checkpoint is not None else inference.get("checkpoint")
    inference["checkpoint"] = _resolve_project_path(checkpoint)
    if args.device:
        inference["device"] = args.device
    if args.start_seconds is not None:
        inference["default_start_seconds"] = args.start_seconds
    if args.end_seconds is not None:
        inference["default_end_seconds"] = args.end_seconds
    if args.threshold is not None:
        inference["decision_threshold"] = args.threshold
    config["inference"] = inference
    return config


def build_output_dir(base_dir: str | Path, edf_path: str | Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(base_dir).expanduser().resolve() / f"{Path(edf_path).stem}_{timestamp}"


def run(args: argparse.Namespace) -> int:
    config = prepare_config(args)
    context = EEGSessionContext(config=config)
    context.register_edf(args.edf)
    context.set_predictor(CheckpointPredictor.from_config(config))

    output_root = build_output_dir(args.output_dir, args.edf)
    logger = SessionJSONLogger(output_root)
    agent = EpilepsyReActAgent(context, no_llm=args.no_llm)

    if args.interactive:
        print("EpilepsyAgent 已注册 EDF。输入问题，输入 exit 结束。")
        try:
            while True:
                try:
                    query = input("\n你：").strip()
                except EOFError:
                    break
                if not query:
                    continue
                if query.lower() in EXIT_COMMANDS:
                    break
                result = agent.run(query)
                print(f"\nEpilepsyAgent：{result.response}")
                if args.print_json:
                    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
                logger.save(context)
        except KeyboardInterrupt:
            print("\n检测到中断，正在保存会话。", file=sys.stderr)
    else:
        query = args.query or "请对当前注册的 EEG 回放窗口进行发作预测。"
        result = agent.run(query)
        if args.print_json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.response)

    session_dir = logger.save(context)
    print(f"日志已保存到: {session_dir}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the non-diagnostic EpilepsyAgent tool framework on an EDF recording. "
            "Without a valid checkpoint, prediction fails closed as unavailable."
        )
    )
    parser.add_argument("--edf", required=True, help="EDF path registered in this session.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Epilepsy config JSON.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override inference.checkpoint; an empty/missing checkpoint returns unavailable.",
    )
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or cuda.")
    parser.add_argument("--start-seconds", type=float, default=None)
    parser.add_argument("--end-seconds", type=float, default=None)
    parser.add_argument("--threshold", type=float, choices=None, default=None)
    parser.add_argument("--query", default=None, help="Single-turn user query.")
    parser.add_argument("--interactive", action="store_true", help="Start a multi-turn CLI.")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable OpenAI-compatible calls and use deterministic tool routing.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "agent"),
        help="Root directory for JSON session logs.",
    )
    parser.add_argument("--print-json", action="store_true", help="Print the full turn JSON.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if (
        args.start_seconds is not None
        and args.end_seconds is not None
        and args.end_seconds <= args.start_seconds
    ):
        parser.error("--end-seconds must be greater than --start-seconds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
