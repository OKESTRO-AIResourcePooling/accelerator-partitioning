# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""README의 명령행 출력 예시가 실제 출력과 같은지 확인한다."""
import pathlib
import re
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_readme_cli_blocks_match_actual_output():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n\$ python (-m okestro_partition [^\n]+)\n(.*?)```", text, re.S)
    assert len(blocks) >= 4
    for cmd, expected in blocks:
        out = subprocess.run([sys.executable, *shlex.split(cmd)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        assert out.rstrip("\n") == expected.rstrip("\n"), cmd
