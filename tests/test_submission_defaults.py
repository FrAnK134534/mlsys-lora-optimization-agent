from pathlib import Path

import pytest

from main import (
    build_argument_parser,
    resolve_final_report_path,
    resolve_output_dir,
    validate_submission_paths,
)


def test_submission_defaults_match_course_paths() -> None:
    args = build_argument_parser().parse_args([])

    assert str(args.spec) == "/target/target_spec.json"
    assert str(resolve_output_dir(args, submission_mode=True)) == "/workspace/artifacts"
    assert str(resolve_final_report_path(args, submission_mode=True)) == "/workspace/output.json"


def test_validate_submission_paths_rejects_extra_output_dir() -> None:
    with pytest.raises(RuntimeError):
        validate_submission_paths(
            output_dir=Path("/workspace/output.bad"),
            final_report_path=Path("/workspace/output.json"),
        )
