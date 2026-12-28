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
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\necho '0, 35'\n")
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


def test_dump_telemetry_propagates_cuobjdump_failure() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        obj = t / "partial.cu.o"
        obj.write_bytes(b"")
        _mk_exec(
            bdir / "cuobjdump",
            '#!/usr/bin/env bash\n'
            'printf "Function : _Z9mul_mat_qv\\n  REG:64 STACK:0\\n"\n'
            'exit 1\n',
        )
        env = dict(os.environ, CUOBJDUMP=str(bdir / "cuobjdump"))
        p_stdout = subprocess.run(
            [str(SCRIPTS / "dump_telemetry.sh"), "--all", str(obj)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert p_stdout.returncode != 0 and "cuobjdump pipeline failed" in p_stdout.stderr, p_stdout.stdout + p_stdout.stderr
        out_file = t / "out.txt"
        p_file = subprocess.run(
            [str(SCRIPTS / "dump_telemetry.sh"), "--all", "-o", str(out_file), str(obj)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert p_file.returncode != 0 and "cuobjdump pipeline failed" in p_file.stderr, p_file.stdout + p_file.stderr
        assert not out_file.exists(), "OUT_FILE must not be written on partial cuobjdump failure"


def test_check_patches_fails_when_first_patch_fails_and_second_succeeds() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        p1 = t / "p1"
        p2 = t / "p2"
        repo.mkdir()
        p1.mkdir()
        p2.mkdir()
        _init_git_repo(repo)
        # First patch passes individual apply --check? No, simulate failure in sequential order:
        # Use a patch_a that fails to apply while patch_b applies cleanly; verify check_sequential_pair fails!
        bad_a = t / "bad_a.patch"
        good_b = t / "good_b.patch"
        bad_a.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-NO_MATCH\n+X\n line3\n")
        good_b.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_B\n line3\n")
        cp_text = (SCRIPTS / "check_patches.sh").read_text()
        start = cp_text.index("check_sequential_pair() {")
        end = cp_text.index("\nif [ -n \"$WITH_DIR\" ]", start)
        fn_src = cp_text[start:end]
        runner = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'TARGET_REPO="{repo}"\n'
            f"{fn_src}\n"
            f'check_sequential_pair "{bad_a}" "{good_b}" "bad_a -> good_b"\n'
        )
        res = subprocess.run(["bash", "-c", runner], capture_output=True, text=True)
        assert res.returncode != 0 and "Sequential composition failed" in res.stderr, res.stdout + res.stderr


def test_verify_fast_cuda_dev_remaps_to_cuda0() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        log = t / "calls.log"
        obj = t / "mmvq.cu.o"
        obj.write_bytes(b"")
        _mk_exec(bdir / "ninja", "#!/usr/bin/env bash\nexit 0\n")
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\necho '0, 35'\n")
        _mk_exec(
            bdir / "cuobjdump",
            '#!/usr/bin/env bash\nprintf "Function : _Z4kernv\\n  REG:32 STACK:0\\n"\n',
        )
        _mk_exec(
            bdir / "test-backend-ops",
            f'#!/usr/bin/env bash\necho "CVD=$CUDA_VISIBLE_DEVICES $*" >> "{log}"\n',
        )
        env = dict(
            os.environ,
            PATH=f"{bdir}:{os.environ['PATH']}",
            CUOBJDUMP=str(bdir / "cuobjdump"),
            CUDA_DEV="1",
        )
        env.pop("DEVICE_NAME", None)
        res = subprocess.run(
            [str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        line = log.read_text().strip()
        assert line == "CVD=1 test -b CUDA0 -o MUL_MAT", line


def test_check_patches_subdir_detects_fileset_mismatch() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        repo = t / "repo"
        pdir = t / "patches"
        sub = t / "scripts"
        repo.mkdir()
        pdir.mkdir()
        sub.mkdir()
        _init_git_repo(repo)
        (repo / "g.txt").write_text("g1\ng2\ng3\n")
        subprocess.run(["git", "-C", str(repo), "add", "g.txt"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add g"], check=True)
        (pdir / "0001-f.patch").write_text(
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2_F\n line3\n"
        )
        (pdir / "combined-g.patch").write_text(
            "--- a/g.txt\n+++ b/g.txt\n@@ -1,3 +1,3 @@\n g1\n-g2\n+g2_G\n g3\n"
        )
        res = subprocess.run(
            [str(SCRIPTS / "check_patches.sh"), str(repo)],
            cwd=str(sub),
            env=dict(os.environ, PATCH_DIR=str(pdir)),
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0 and "File list mismatch" in res.stderr, res.stdout + res.stderr


def test_verify_fast_gpu_idle_and_thermal_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        bdir = t / "bin"
        bdir.mkdir()
        log = t / "ops.log"
        obj = t / "mmvq.cu.o"
        obj.write_bytes(b"")
        _mk_exec(bdir / "ninja", "#!/usr/bin/env bash\nexit 0\n")
        _mk_exec(
            bdir / "cuobjdump",
            '#!/usr/bin/env bash\nprintf "Function : _Z4kernv\\n  REG:32 STACK:0\\n"\n',
        )
        _mk_exec(bdir / "test-backend-ops", f'#!/usr/bin/env bash\necho ran >> "{log}"\n')
        base_env = dict(
            os.environ,
            PATH=f"{bdir}:{os.environ['PATH']}",
            CUOBJDUMP=str(bdir / "cuobjdump"),
            CUDA_DEV="0",
        )

        # (a) Cool + idle -> PASS into Stage 4
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\necho '16, 42'\n")
        r_ok = subprocess.run([str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)], env=base_env, capture_output=True, text=True)
        assert r_ok.returncode == 0 and log.exists(), r_ok.stdout + r_ok.stderr

        # (b) Hot GPU -> FAIL before Stage 4
        log.unlink()
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\necho '0, 90'\n")
        r_hot = subprocess.run([str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)], env=base_env, capture_output=True, text=True)
        assert r_hot.returncode != 0 and "90C" in r_hot.stderr and not log.exists(), r_hot.stdout + r_hot.stderr

        # (c) Occupied GPU -> FAIL before Stage 4
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\necho '4096, 40'\n")
        r_busy = subprocess.run([str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)], env=base_env, capture_output=True, text=True)
        assert r_busy.returncode != 0 and "4096 MiB" in r_busy.stderr and not log.exists(), r_busy.stdout + r_busy.stderr

        # (d) Failing nvidia-smi -> FAIL closed before Stage 4
        _mk_exec(bdir / "nvidia-smi", "#!/usr/bin/env bash\nexit 1\n")
        r_fail = subprocess.run([str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)], env=base_env, capture_output=True, text=True)
        assert r_fail.returncode != 0 and "Failed to query" in r_fail.stderr and not log.exists(), r_fail.stdout + r_fail.stderr

        # (e) Missing nvidia-smi -> FAIL closed before Stage 4
        minimal = t / "nonv"
        minimal.mkdir()
        for tool in ("bash", "realpath", "dirname", "mkdir", "awk", "grep", "cat", "tr", "mktemp", "mv", "rm", "wc"):
            p = subprocess.run(["which", tool], capture_output=True, text=True).stdout.strip()
            if p:
                (minimal / tool).symlink_to(p)
        for name in ("ninja", "cuobjdump", "test-backend-ops"):
            (minimal / name).symlink_to(bdir / name)
        r_miss = subprocess.run(
            [str(SCRIPTS / "verify_fast.sh"), td, obj.name, "MUL_MAT", str(obj)],
            env=dict(base_env, PATH=str(minimal)),
            capture_output=True,
            text=True,
        )
        assert r_miss.returncode != 0 and "nvidia-smi not found" in r_miss.stderr and not log.exists(), r_miss.stdout + r_miss.stderr


if __name__ == "__main__":
    test_verify_fast_relinks_and_audits_all()
    test_verify_fast_cuda_dev_remaps_to_cuda0()
    test_verify_fast_gpu_idle_and_thermal_guard()
    test_dump_telemetry_rejects_zero_kernels()
    test_dump_telemetry_propagates_cuobjdump_failure()
    test_check_patches_sequential_conflict_and_relative_dir()
    test_check_patches_fails_when_first_patch_fails_and_second_succeeds()
    test_check_patches_subdir_detects_fileset_mismatch()
    print("OK: all sm61 tool-wins regression tests passed")
