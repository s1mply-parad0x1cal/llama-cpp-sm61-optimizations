#!/usr/bin/env python3
"""CPU-only regression tests for sm61 tool-wins scripts (PR #2 review fixes)."""
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _mk_exec(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(0o755)
    return path


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    (repo / "f.txt").write_text("line1\nline2\nline3\n")
    subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)


def test_verify_fast_relinks_and_audits_all() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        log = t / "calls.log"
        obj = t / "mmq-instance-q4_k.cu.o"
        obj.write_bytes(b"")
        (bdir / "test-backend-ops").write_text("#!/usr/bin/env bash\necho ops \"$@\" >> " + str(log) + "\n")
        (bdir / "test-backend-ops").chmod(0o755)
        _mk_exec(bdir / "ninja", f'#!/usr/bin/env bash\necho ninja "$@" >> "{log}"\n')
        _mk_exec(
            bdir / "cuobjdump",
            '#!/usr/bin/env bash\n'
            'printf "Function : _Z9mul_mat_qv\\n  REG:64 STACK:0\\n"\n',
        )
        env = dict(os.environ, PATH=f"{bdir}:{os.environ['PATH']}", CUOBJDUMP=str(bdir / "cuobjdump"))
        dr = subprocess.run(
            [str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=dict(env, DRY_RUN="1"),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--all" in dr.stdout and "ggml-cuda test-backend-ops" in dr.stdout, dr.stdout

        res = subprocess.run(
            [str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        calls = log.read_text().splitlines()
        assert len(calls) == 3, calls
        assert calls[0] == f"ninja -C {td} {obj.name}", calls
        assert calls[1] == f"ninja -C {td} ggml-cuda test-backend-ops", calls
        assert calls[2].startswith("ops test -b CUDA0 -o MUL_MAT"), calls
        telem = (t / "verify_fast" / "res_usage.txt").read_text()
        assert "mul_mat_q" in telem, telem


def test_dump_telemetry_rejects_zero_kernels() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        obj = t / "empty.cu.o"
        obj.write_bytes(b"")
        _mk_exec(bdir / "cuobjdump", "#!/usr/bin/env bash\nexit 0\n")
        p = subprocess.run(
            [str(SCRIPTS / "dump_telemetry.sh"), "--all", str(obj)],
            env=dict(os.environ, CUOBJDUMP=str(bdir / "cuobjdump")),
            capture_output=True,
            text=True,
        )
        assert p.returncode != 0 and "Zero kernels" in p.stderr, p.stdout + p.stderr

        # Verify verify_fast also fails if telemetry outputs 0 kernels
        _mk_exec(bdir / "ninja", "#!/usr/bin/env bash\nexit 0\n")
        p2 = subprocess.run(
            [str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=dict(os.environ, PATH=f"{bdir}:{os.environ['PATH']}", CUOBJDUMP=str(bdir / "cuobjdump")),
            capture_output=True,
            text=True,
        )
        assert p2.returncode != 0, p2.stdout + p2.stderr


def test_check_patches_sequential_conflict_and_relative_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        p1 = t / "p1"
        p2 = t / "p2"
        repo.mkdir()
        p1.mkdir()
        p2.mkdir()
        _init_git_repo(repo)
        # Two patches touching the same line differently: each applies cleanly alone,
        # but sequential composition must fail.
        patch_a = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n"
            " line1\n-line2\n+line2_A\n line3\n"
        )
        patch_b = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n"
            " line1\n-line2\n+line2_B\n line3\n"
        )
        (p1 / "0001-a.patch").write_text(patch_a)
        (p1 / "combined-a.patch").write_text(patch_a)
        (p2 / "combined-b.patch").write_text(patch_b)

        res = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo), "--with", "p2"],
            cwd=str(t),
            env=dict(os.environ, PATCH_DIR="p1"),
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0 and "Sequential composition failed" in res.stderr, res.stdout + res.stderr
        # Ensure repo index & working tree were not modified
        assert (repo / "f.txt").read_text() == "line1\nline2\nline3\n"
        assert subprocess.check_output(["git", "-C", str(repo), "status", "--short"], text=True) == ""


if __name__ == "__main__":
    test_verify_fast_relinks_and_audits_all()
    test_dump_telemetry_rejects_zero_kernels()
    test_check_patches_sequential_conflict_and_relative_dir()
    print("OK: all sm61 tool-wins regression tests passed")
