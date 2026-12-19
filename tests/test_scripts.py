import stat
import subprocess
from pathlib import Path


def test_live_smoke_test_script_is_executable_and_valid_shell() -> None:
    script = Path("phase1/scripts/live_smoke_test.sh")

    assert script.exists()
    assert bool(script.stat().st_mode & stat.S_IXUSR)

    completed = subprocess.run(
        ["bash", "-n", str(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
