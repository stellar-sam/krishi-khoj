from huggingface_hub import snapshot_download
for repo in ["pramanikkunal65/GovtScheme_AI", "Omegaindebt/Kisan_Call_Centre_Transcripts"]:
    p = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=f"data/raw/{repo.split('/')[1]}")
    print("done", repo, p, flush=True)
