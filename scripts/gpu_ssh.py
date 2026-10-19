# -*- coding: utf-8 -*-
"""在 GPU 实例上跑 E25/E26（paramiko，密码从环境变量读取）。"""
import os, sys, time
import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 14655
USER = "root"
PASS = os.environ["GPU_PASS"]
PY = "/root/miniconda3/bin/python"
WORK = "/root/gpu_driftlab"


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30, banner_timeout=30)
    return c


def run(c, cmd, timeout=1800, label=""):
    print(f"\n$ {label or cmd[:90]}", flush=True)
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout, get_pty=False)
    out = stdout.read().decode(errors="ignore")
    err = stderr.read().decode(errors="ignore")
    if out.strip():
        print(out.strip()[-4000:], flush=True)
    if err.strip():
        print("[stderr]", err.strip()[-1500:], flush=True)
    return out, err


def put(c, local, remote):
    sftp = c.open_sftp()
    sftp.put(local, remote)
    sftp.close()
    print("uploaded", remote, flush=True)


def get(c, remote, local):
    sftp = c.open_sftp()
    sftp.get(remote, local)
    sftp.close()
    print("downloaded", local, flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "setup"
    local_bundle = sys.argv[2] if len(sys.argv) > 2 else None
    c = connect()

    if which == "setup":
        run(c, f"mkdir -p {WORK}")
        put(c, local_bundle, f"{WORK}/repo.bundle")
        run(c, f"cd {WORK} && rm -rf repo && git clone repo.bundle repo && cd repo && git log --oneline -1")
        run(c, f"{PY} -m pip install -q --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple transformers accelerate 2>&1 | tail -3", timeout=900)
        run(c, f"{PY} -m pip install -q --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple torchao bitsandbytes 2>&1 | tail -3", timeout=900)
        run(c, f"{PY} -c \"import transformers, torch;print('transformers',transformers.__version__,'torch',torch.__version__)\"")
        run(c, "ls /root/autodl-tmp/models 2>/dev/null | head; ls /root/autodl-tmp/hf 2>/dev/null | head")

    elif which == "e25":
        env = "HF_ENDPOINT=https://hf-mirror.com HF_HOME=/root/autodl-tmp/hf TRANSFORMERS_NO_ADVISORY_WARNINGS=1"
        run(c, f"cd {WORK}/repo && {env} {PY} experiments/gpu/e25_batch_invariance.py "
               f"--model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --out results/gpu/e25_batch.json",
            timeout=2400, label="E25 batch invariance")

    elif which == "e26":
        env = "HF_ENDPOINT=https://hf-mirror.com HF_HOME=/root/autodl-tmp/hf TRANSFORMERS_NO_ADVISORY_WARNINGS=1"
        run(c, f"cd {WORK}/repo && {env} {PY} experiments/gpu/e26_real_quant.py "
               f"--model Qwen/Qwen2.5-0.5B-Instruct --dtype float16 --out results/gpu/e26_realquant.json",
            timeout=2400, label="E26 real quant")

    elif which == "fetch":
        outdir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "gpu"))
        os.makedirs(outdir, exist_ok=True)
        for name in ("e25_batch.json", "e26_realquant.json"):
            try:
                get(c, f"{WORK}/repo/results/gpu/{name}", os.path.join(outdir, name))
            except Exception as exc:  # noqa: BLE001
                print("fetch failed", name, exc)

    elif which == "cat":
        run(c, f"cat {WORK}/repo/results/gpu/e25_batch.json 2>/dev/null | head -60")
        run(c, f"cat {WORK}/repo/results/gpu/e26_realquant.json 2>/dev/null | head -60")

    c.close()


if __name__ == "__main__":
    main()
