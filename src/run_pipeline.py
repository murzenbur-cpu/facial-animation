import argparse
import os
import pathlib as plb
import subprocess
import sys

from project_paths import get_data_root, paths, ensure_dirs


STAGES = {
    "wav": "2.extract_wav.py",
    "features": "3.extract_feature.py",
    "spectrogram": "4.extract_spectrogram.py",
    "ctf": "6.create_spectrogram_CTF.py",
    "train": "7.train_end2end.py",
    "infer": "infer_pretrained.py",
    "eval": "9.eval_speech.py",
    "render": "shape_renderer.py",
}


def build_process_env(python_executable):
    env = os.environ.copy()
    python_path = plb.Path(python_executable)
    env_root = python_path.parent
    conda_dll_dirs = [
        env_root,
        env_root / "Library" / "bin",
        env_root / "Scripts",
        env_root / "DLLs",
    ]
    existing = env.get("PATH", "")
    prefix = os.pathsep.join(str(path) for path in conda_dll_dirs if path.exists())
    if prefix:
        env["PATH"] = prefix + os.pathsep + existing
    return env


def run_stage(script_dir, stage, data_root, extra_args, python_executable):
    script = script_dir / STAGES[stage]
    command = [python_executable, str(script), "--data-root", str(data_root)] + extra_args
    print("Running " + stage + ": " + " ".join(command))
    env = build_process_env(python_executable)
    try:
        subprocess.check_call(command, env=env)
    except subprocess.CalledProcessError as exc:
        # CNTK may terminate with a native Windows status code in some environments.
        # Retry inference once using the built-in fallback path.
        if stage == "infer" and exc.returncode == 3228369022 and env.get("SFA_DISABLE_CNTK", "").strip() == "":
            retry_env = dict(env)
            retry_env["SFA_DISABLE_CNTK"] = "1"
            print("CNTK inference crashed (3228369022). Retrying infer with SFA_DISABLE_CNTK=1.")
            subprocess.check_call(command, env=retry_env)
            return
        raise


def main():
    parser = argparse.ArgumentParser(description="Run the speech-driven facial animation pipeline")
    parser.add_argument("--data-root", default=None, help="Single root folder for downloaded data and generated files")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=list(STAGES.keys()) + ["preprocess", "all"],
        default=["preprocess"],
        help="Stages to run. preprocess means wav features spectrogram.",
    )
    parser.add_argument("stage_args", nargs=argparse.REMAINDER, help="Extra args passed to each selected stage")
    args = parser.parse_args()
    python_executable = os.environ.get("SFA_PYTHON_EXE") or sys.executable

    data_root = get_data_root(args.data_root)
    pipeline_paths = paths(data_root)
    ensure_dirs(
        pipeline_paths["video"],
        pipeline_paths["speech"],
        pipeline_paths["features"],
        pipeline_paths["speech_dir"],
        pipeline_paths["exp_labels"],
        pipeline_paths["frontal_faces"],
        pipeline_paths["outputs"],
        pipeline_paths["models"],
    )

    selected = []
    for stage in args.stages:
        if stage == "preprocess":
            selected.extend(["wav", "features", "spectrogram"])
        elif stage == "all":
            selected.extend(["wav", "features", "spectrogram", "ctf", "train", "eval", "render"])
        else:
            selected.append(stage)

    # Keep legacy behavior: selecting infer should also render videos.
    if "infer" in selected and "render" not in selected:
        selected.append("render")

    script_dir = plb.Path(__file__).resolve().parent
    for stage in selected:
        run_stage(script_dir, stage, data_root, args.stage_args, python_executable)


if __name__ == "__main__":
    main()
