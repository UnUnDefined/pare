//! Exercise the actual launchers without invoking a compiler or planner.
use std::process::Command;

#[test]
fn launchers_preserve_argv_mode_and_status() {
    let check = r#"
import json, os, pathlib, shutil, subprocess, sys, tempfile
args = ['a b', '', 'a"b', "a'b", '$HOME', '$(false)', '*', '--', '-option', 'line\nbreak', 'é']
with tempfile.TemporaryDirectory(dir="src") as tmp:
    root = pathlib.Path(tmp).resolve()
    (root / "bin").mkdir()
    stubs = root / "evis_cli"
    stubs.mkdir()
    (stubs / "__init__.py").touch()
    for name in ["cc", "main"]:
        (stubs / (name + ".py")).write_text("""
import json, os, sys
def main(argv, **kwargs):
    print(json.dumps([argv, kwargs, sys.executable]))
    return int(os.environ['STATUS'])
""")
    interpreter = root / "test python3"
    interpreter.symlink_to(sys.executable)
    env = dict(PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1", PATH=str(root))
    for name in ['evis', 'evis-cc', 'evis-c++']:
        script = root / "bin" / name
        shutil.copy2("bin/" + name, script, follow_symlinks=False)
        expected = {} if name == 'evis' else {'cxx': name.endswith('++')}
        def run(python, code):
            return subprocess.run([sys.executable, "-B", script, *args], capture_output=True,
                env=dict(env, EVIS_PYTHON=str(python), STATUS=str(code)), timeout=15)
        for python, code, status in [("", 0, 0), (interpreter, 23, 23), (interpreter.name, -9, 137)]:
            result = run(python, code)
            assert result.returncode == status, result
            assert json.loads(result.stdout) == [args, expected, str(interpreter) if python else sys.executable], result
        for path, status in [(root / "no python", 127), (root, 126)]:
            result = run(path, 0)
            assert result.returncode == status and b"Traceback" not in result.stderr, result
"#;
    let output = Command::new("python3")
        .args(["-B", "-c", check])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
