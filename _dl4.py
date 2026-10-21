import os, time, paramiko, pathlib
c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("connect.nma1.seetacloud.com", port=41577, username="root", password=os.environ["GPU_PASS"], timeout=30, banner_timeout=30)
sftp = c.open_sftp()
dst = pathlib.Path(r"D:\my_projects\_hb")
dst.mkdir(parents=True, exist_ok=True)
for name in ("M500L_S9lite.pt", "M500L_S10.pt", "M500L_S11.pt", "M500L_REPAIR.pt"):
    src = f"/root/autodl-tmp/pretrain500/{name}"
    out = dst / name
    if out.exists() and out.stat().st_size > 1_000_000_000:
        print("skip", name, out.stat().st_size, flush=True); continue
    t0 = time.time()
    sftp.get(src, str(out))
    print(f"got {name} {out.stat().st_size/1e9:.2f} GB in {time.time()-t0:.0f}s", flush=True)
sftp.close(); c.close()
