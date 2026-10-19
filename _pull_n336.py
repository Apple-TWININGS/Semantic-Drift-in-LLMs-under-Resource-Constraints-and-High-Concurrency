import os, paramiko, time
c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("connect.nma1.seetacloud.com", port=15553, username="root", password=os.environ["TRAIN_PASS"],
          timeout=30, banner_timeout=30)
sftp = c.open_sftp()
t0 = time.time()
def prog(a, b):
    if b and int(b) % (200*1024*1024) < 65536:
        print(f"  {a/1e6:.0f}/{b/1e6:.0f} MB ({a/max(b,1)*100:.0f}%) {a/1e6/max(time.time()-t0,1e-9):.1f} MB/s", flush=True)
sftp.get("/root/autodl-tmp/n336/N336.latest.pt", r"D:\my_projects\_sft250m\n336\N336.latest.pt", callback=prog)
print("done", round(time.time()-t0,1), "s", flush=True)
# tokenizer 目录
def getdir(remote, local):
    os.makedirs(local, exist_ok=True)
    for f in sftp.listdir_attr(remote):
        rp = remote + "/" + f.filename; lp = os.path.join(local, f.filename)
        if f.st_mode & 0o40000: getdir(rp, lp)
        else: sftp.get(rp, lp)
getdir("/root/autodl-tmp/tokenizer65k", r"D:\my_projects\_sft250m\n336\tokenizer65k")
print("tokenizer done", flush=True)
sftp.close(); c.close()
